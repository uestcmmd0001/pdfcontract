from __future__ import annotations
"""语义判断 — 调用 LLM 判断条款差异，输出三类置信度。"""

import logging
from typing import Optional

from pmod.llm.prompts import (
    SEMANTIC_JUDGE_PROMPT_VERSION,
    SEMANTIC_JUDGE_SYSTEM_PROMPT,
    SEMANTIC_JUDGE_USER_PROMPT_TEMPLATE,
)
from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.models.schemas import (
    ClauseBlock, EvidenceItem, LLMJudgeResult, MatchedPair,
)
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import similarity

logger = logging.getLogger("pdf_compare")

_SKIP_LLM_THRESHOLD = 0.97  # 文本高度一致时跳过 LLM


def judge_pairs_with_llm(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
    client: QwenClient,
    cache: FileCache,
    max_pairs: int = 0,
) -> list[LLMJudgeResult]:
    """
    对匹配对调用 LLM 做语义判断。
    max_pairs > 0 时只调用前 N 个优先级最高的候选。
    """
    # 按优先级排序：有证据差异 > 特殊 match_type > 普通匹配
    def _priority(pair: MatchedPair) -> tuple:
        has_evidence = 1 if evidence_map.get(pair.pair_id) else 0
        type_pri = {
            "missing_in_right": 0, "extra_in_right": 1,
            "covered_by_parent": 2,
            "low_confidence": 3, "clause_no": 4, "title": 5, "text": 6,
        }.get(pair.match_type, 9)
        return (-has_evidence, type_pri)

    sorted_pairs = sorted(pairs, key=_priority)
    call_ids = {p.pair_id for p in (sorted_pairs[:max_pairs] if max_pairs > 0 else sorted_pairs)}

    logger.info(f"LLM 判断: 共 {len(pairs)} 对，实际调用 {len(call_ids)} 对")

    results: list[LLMJudgeResult] = []
    for pair in pairs:
        if pair.pair_id in call_ids:
            result = _judge_pair(pair, left_map, right_map, evidence_map, client, cache)
        else:
            result = LLMJudgeResult(
                pair_id=pair.pair_id,
                is_different=False,
                diff_type="未调用LLM",
                severity="none",
                summary="未进入本轮LLM判断",
                diff_confidence=0.5,
                need_human_review=pair.need_human_review,
            )
        results.append(result)

    return results


def _judge_pair(
    pair: MatchedPair,
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
    client: QwenClient,
    cache: FileCache,
) -> LLMJudgeResult:

    # 缺失/新增直接生成结果
    if pair.match_type == "missing_in_right":
        lc = left_map.get(pair.left_clause_id or "")
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="缺失",
            severity="high",
            summary=f"右侧 PDF 缺少该条款: {(lc.title or lc.clause_no or '未知') if lc else '未知'}",
            diff_confidence=0.95,
            need_human_review=True,
        )

    if pair.match_type == "extra_in_right":
        rc = right_map.get(pair.right_clause_id or "")
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="新增",
            severity="medium",
            summary=f"右侧 PDF 新增条款: {(rc.title or rc.clause_no or '未知') if rc else '未知'}",
            diff_confidence=0.95,
            need_human_review=True,
        )

    if pair.match_type == "covered_by_parent":
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="已被父条款覆盖，需复核",
            severity="low",
            summary="该条款未找到独立对应块，但疑似已包含在对方父条款或合并条款中，建议人工复核匹配关系。",
            diff_confidence=0.85,
            need_human_review=True,
        )

    lc = left_map.get(pair.left_clause_id or "")
    rc = right_map.get(pair.right_clause_id or "")
    if not lc or not rc:
        return _fallback(pair.pair_id, "条款数据缺失")

    l_text = lc.text or ""
    r_text = rc.text or ""

    # 高相似度且无证据差异时跳过 LLM
    evidence = evidence_map.get(pair.pair_id, [])
    text_sim = similarity(l_text, r_text)
    if text_sim >= _SKIP_LLM_THRESHOLD and not evidence:
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=False,
            diff_type="无差异",
            severity="none",
            summary="文本高度一致，无实质差异",
            diff_confidence=0.95,
            need_human_review=False,
        )

    evidence_summary = _format_evidence(evidence) or "无字段证据"

    cache_key = FileCache.make_key(
        l_text[:500], r_text[:500], evidence_summary, SEMANTIC_JUDGE_PROMPT_VERSION
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return LLMJudgeResult(**cached)

    def _source_label(clause) -> str:
        if not clause or not clause.source_blocks:
            return "未知来源"
        bid = clause.source_blocks[0]
        if "_ocr_" in bid or "_scl_" in bid:
            return "pdf_ocr（扫描件OCR）"
        return "pdf_text（电子文本）"

    prompt = SEMANTIC_JUDGE_USER_PROMPT_TEMPLATE.format(
        left_text=l_text[:1500],
        right_text=r_text[:1500],
        evidence_summary=evidence_summary,
        match_confidence=pair.match_confidence,
        left_source_type=_source_label(lc),
        right_source_type=_source_label(rc),
    )

    raw_response = None
    parsed = None
    for attempt in range(1, 3):
        try:
            raw_response = client.chat_text(
                messages=[
                    {"role": "system", "content": SEMANTIC_JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            parsed = extract_json_from_text(raw_response)
            if parsed:
                break
            logger.warning(f"LLM JSON 解析失败 {pair.pair_id} attempt {attempt}")
        except Exception as e:
            logger.warning(f"LLM 调用失败 {pair.pair_id} attempt {attempt}: {e}")

    if not parsed:
        return _fallback(pair.pair_id, "LLM调用或JSON解析失败", raw_response)

    result = LLMJudgeResult(
        pair_id=pair.pair_id,
        is_different=parsed.get("is_different", True),
        diff_type=parsed.get("diff_type", "未知"),
        severity=parsed.get("severity", "medium"),
        summary=parsed.get("summary", ""),
        details=parsed.get("details", []),
        diff_confidence=float(parsed.get("diff_confidence", 0.7)),
        need_human_review=parsed.get("need_human_review", True),
        raw_response=raw_response,
    )

    cache.set(cache_key, {
        "pair_id": result.pair_id,
        "is_different": result.is_different,
        "diff_type": result.diff_type,
        "severity": result.severity,
        "summary": result.summary,
        "details": result.details,
        "diff_confidence": result.diff_confidence,
        "need_human_review": result.need_human_review,
        "raw_response": None,
    })

    return result


def _format_evidence(evidence: list[EvidenceItem]) -> str:
    if not evidence:
        return ""
    lines = []
    for e in evidence:
        lines.append(f"- {e.field}: 左侧={e.left_value}, 右侧={e.right_value} ({e.context})")
    return "\n".join(lines)


def _fallback(pair_id: str, reason: str, raw: Optional[str] = None) -> LLMJudgeResult:
    return LLMJudgeResult(
        pair_id=pair_id,
        is_different=True,
        diff_type="未知",
        severity="medium",
        summary=f"自动判断失败，需人工复核（原因：{reason}）",
        diff_confidence=0.3,
        need_human_review=True,
        raw_response=raw,
    )

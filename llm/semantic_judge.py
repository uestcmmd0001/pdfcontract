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
from pmod.utils.text_utils import normalize_for_compare, similarity

logger = logging.getLogger("pdf_compare")

_SKIP_LLM_THRESHOLD = 0.97  # 文本高度一致时跳过 LLM
_MERGED_MATCH_TYPES = {
    "covered_by_parent",
    "repaired_unmatched_pair",
    "appendix_local_match",
    "attachment_parse_issue_pair",
    "parent_to_children",
    "children_to_parent",
}


def judge_pairs_with_llm(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
    client: QwenClient,
    cache: FileCache,
    max_pairs: int = 0,
    truncation_flags: dict | None = None,
    truncation_repairs: dict | None = None,
    orphan_presence_repairs: dict | None = None,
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
            "covered_by_parent": 2, "repaired_unmatched_pair": 2,
            "appendix_local_match": 2, "attachment_parse_issue_pair": 2,
            "parent_to_children": 2, "children_to_parent": 2,
            "low_confidence": 3, "clause_no": 4, "title": 5, "text": 6,
        }.get(pair.match_type, 9)
        return (-has_evidence, type_pri)

    sorted_pairs = sorted(pairs, key=_priority)
    call_ids = {p.pair_id for p in (sorted_pairs[:max_pairs] if max_pairs > 0 else sorted_pairs)}

    logger.info(f"LLM 判断: 共 {len(pairs)} 对，实际调用 {len(call_ids)} 对")

    results: list[LLMJudgeResult] = []
    for pair in pairs:
        if pair.pair_id in call_ids:
            result = _judge_pair(
                pair, left_map, right_map, evidence_map, client, cache,
                truncation_flags or {}, truncation_repairs or {},
                orphan_presence_repairs or {},
            )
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
    truncation_flags: dict | None = None,
    truncation_repairs: dict | None = None,
    orphan_presence_repairs: dict | None = None,
) -> LLMJudgeResult:

    # 缺失/新增直接生成结果
    if pair.match_type == "missing_in_right":
        presence_repair = (orphan_presence_repairs or {}).get(pair.pair_id)
        if presence_repair:
            from pmod.processing.repairs.orphan_presence_repairer import (
                repair_is_present_and_consistent,
                repair_issue_summary,
                repair_status,
            )

            status = repair_status(presence_repair)
            if repair_is_present_and_consistent(presence_repair):
                return LLMJudgeResult(
                    pair_id=pair.pair_id,
                    is_different=False,
                    diff_type="无差异",
                    severity="none",
                    summary="缺失项已在对侧PDF原图局部区域找到可见对应文字，判定为OCR/切块漏识别而非合同缺失。",
                    diff_confidence=0.90,
                    need_human_review=False,
                )
            if status in ("unreadable", "error"):
                return LLMJudgeResult(
                    pair_id=pair.pair_id,
                    is_different=True,
                    diff_type="系统解析异常/局部可见性核验",
                    severity="low",
                    summary=repair_issue_summary(presence_repair),
                    diff_confidence=0.85,
                    need_human_review=True,
                )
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
        presence_repair = (orphan_presence_repairs or {}).get(pair.pair_id)
        if presence_repair:
            from pmod.processing.repairs.orphan_presence_repairer import (
                repair_is_present_and_consistent,
                repair_issue_summary,
                repair_status,
            )

            status = repair_status(presence_repair)
            if repair_is_present_and_consistent(presence_repair):
                return LLMJudgeResult(
                    pair_id=pair.pair_id,
                    is_different=False,
                    diff_type="无差异",
                    severity="none",
                    summary="新增项已在对侧PDF原图局部区域找到可见对应文字，判定为OCR/切块漏识别而非合同新增。",
                    diff_confidence=0.90,
                    need_human_review=False,
                )
            if status in ("unreadable", "error"):
                return LLMJudgeResult(
                    pair_id=pair.pair_id,
                    is_different=True,
                    diff_type="系统解析异常/局部可见性核验",
                    severity="low",
                    summary=repair_issue_summary(presence_repair),
                    diff_confidence=0.85,
                    need_human_review=True,
                )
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

    if pair.match_type == "repaired_unmatched_pair":
        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        l_text = lc.text if lc else ""
        r_text = rc.text if rc else ""
        text_sim = similarity(l_text, r_text)
        if text_sim >= 0.94:
            return LLMJudgeResult(
                pair_id=pair.pair_id,
                is_different=False,
                diff_type="无差异",
                severity="none",
                summary="缺失/新增镜像项已重新配对，文本高度相似。",
                diff_confidence=0.90,
                need_human_review=False,
            )
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="已重新配对，需复核",
            severity="low",
            summary="该项原本分别落入缺失和新增，现按编号、页码、上下文和可见文本重新配对，建议人工复核匹配关系。",
            diff_confidence=0.80,
            need_human_review=True,
        )

    if pair.match_type == "appendix_local_match":
        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        text_sim = similarity(lc.text if lc else "", rc.text if rc else "")
        if text_sim >= 0.94:
            return LLMJudgeResult(
                pair_id=pair.pair_id,
                is_different=False,
                diff_type="无差异",
                severity="none",
                summary="附件内局部编号条款已重新配对，文本高度一致。",
                diff_confidence=0.92,
                need_human_review=False,
            )
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="附件内局部配对，需复核",
            severity="low",
            summary="该附件内编号条款按同附件、同页和文本相似度重新配对，建议抽查确认。",
            diff_confidence=0.80,
            need_human_review=True,
        )

    if pair.match_type == "attachment_parse_issue_pair":
        return LLMJudgeResult(
            pair_id=pair.pair_id,
            is_different=True,
            diff_type="解析异常/附件OCR不完整",
            severity="medium",
            summary=(
                "同一附件在一侧识别为完整正文/表格，另一侧仅识别到标题、签署或盖章信息；"
                "这更可能是扫描件/OCR解析不完整，不能判定为真实新增或缺失，需人工核查原PDF。"
            ),
            diff_confidence=0.90,
            need_human_review=True,
        )

    lc = left_map.get(pair.left_clause_id or "")
    rc = right_map.get(pair.right_clause_id or "")
    if not lc or not rc:
        return _fallback(pair.pair_id, "条款数据缺失")

    repair_result = (truncation_repairs or {}).get(pair.pair_id)
    if repair_result:
        from pmod.processing.repairs.truncation_repairer import (
            repair_is_consistent,
            repair_status,
        )

        status = repair_status(repair_result)
        if status == "continued_text_found" and repair_is_consistent(repair_result):
            return LLMJudgeResult(
                pair_id=pair.pair_id,
                is_different=False,
                diff_type="无差异",
                severity="none",
                summary="疑似OCR截断已通过局部扩展识别修复，修复文本与对侧一致。",
                diff_confidence=0.92,
                need_human_review=False,
            )
        if status in ("unreadable", "error"):
            return LLMJudgeResult(
                pair_id=pair.pair_id,
                is_different=True,
                diff_type="系统解析异常/局部区域不可读",
                severity="low",
                summary="疑似OCR截断已做局部扩展识别，但局部区域仍不可读或修复失败，需人工核查原PDF。",
                diff_confidence=0.88,
                need_human_review=True,
            )

    l_text = lc.text or ""
    r_text = rc.text or ""
    prompt_l_text, prompt_r_text, crop_note = _texts_for_prompt(pair, lc, rc)
    repair_note = _apply_truncation_repair_to_prompt(
        pair.pair_id, repair_result, prompt_l_text, prompt_r_text
    )
    prompt_l_text, prompt_r_text, repair_note_text = repair_note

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
    if crop_note:
        evidence_summary = f"{evidence_summary}\n- 匹配裁剪提示: {crop_note}"
    if repair_note_text:
        evidence_summary = f"{evidence_summary}\n- OCR截断局部修复: {repair_note_text}"
    truncation_hint = _format_truncation_hint(pair.pair_id, truncation_flags or {})
    if truncation_hint:
        evidence_summary = f"{evidence_summary}\n{truncation_hint}"

    cache_key = FileCache.make_key(
        prompt_l_text[:500], prompt_r_text[:500], evidence_summary, SEMANTIC_JUDGE_PROMPT_VERSION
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
        left_text=prompt_l_text[:1500],
        right_text=prompt_r_text[:1500],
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


def _texts_for_prompt(
    pair: MatchedPair,
    lc: ClauseBlock,
    rc: ClauseBlock,
) -> tuple[str, str, str]:
    """父子/归并匹配进入 LLM 前，只截取最相关的可见子段。"""
    l_text = lc.text or ""
    r_text = rc.text or ""
    if pair.match_type not in _MERGED_MATCH_TYPES:
        return l_text, r_text, ""

    if len(l_text) <= 120 or len(r_text) <= 120:
        return l_text, r_text, ""

    if len(l_text) < len(r_text):
        cropped = _extract_related_segment(r_text, lc)
        if cropped and len(cropped) < len(r_text):
            return l_text, cropped, "右侧为父块或合并块，已按左侧条款编号/标题裁剪相关子段供语义判断。"
    else:
        cropped = _extract_related_segment(l_text, rc)
        if cropped and len(cropped) < len(l_text):
            return cropped, r_text, "左侧为父块或合并块，已按右侧条款编号/标题裁剪相关子段供语义判断。"

    return l_text, r_text, ""


def _format_truncation_hint(pair_id: str, truncation_flags: dict) -> str:
    flag = truncation_flags.get(pair_id) if truncation_flags else None
    if not flag:
        return ""
    if hasattr(flag, "__dataclass_fields__"):
        suspected = getattr(flag, "suspected", False)
        short_side = getattr(flag, "short_side", "")
        ratio = getattr(flag, "length_ratio", 0)
        reason = getattr(flag, "reason", "")
    elif isinstance(flag, dict):
        suspected = bool(flag.get("suspected"))
        short_side = flag.get("short_side", "")
        ratio = flag.get("length_ratio", 0)
        reason = flag.get("reason", "")
    else:
        return ""
    if not suspected:
        return ""
    return (
        "- 系统截断提示: 本匹配对已被规则标记为疑似OCR跨页/页底截断"
        f"（短侧={short_side}, 长度比例={ratio}, 原因={reason}）。"
        "请只比较两侧共同可见且可确认的文本部分；不要仅因短侧缺少后半句就判定合同正文缺失、删除或实质变化。"
        "如果共同可见部分一致，且差异只来自短侧截断后的不可见内容，请输出 diff_type=\"系统解析异常/OCR截断\"，"
        "severity=\"low\"，need_human_review=true。"
    )


def _apply_truncation_repair_to_prompt(
    pair_id: str,
    repair_result,
    left_text: str,
    right_text: str,
) -> tuple[str, str, str]:
    if not repair_result:
        return left_text, right_text, ""
    if hasattr(repair_result, "__dataclass_fields__"):
        status = getattr(repair_result, "status", "")
        side = getattr(repair_result, "side", "")
        repaired_text = getattr(repair_result, "repaired_text", "") or ""
        confidence = getattr(repair_result, "confidence", 0)
        consistency = getattr(repair_result, "consistency", "")
    elif isinstance(repair_result, dict):
        status = repair_result.get("status") or ""
        side = repair_result.get("side") or ""
        repaired_text = repair_result.get("repaired_text") or ""
        confidence = repair_result.get("confidence") or 0
        consistency = repair_result.get("consistency") or ""
    else:
        return left_text, right_text, ""

    if status != "continued_text_found" or not repaired_text:
        if status in ("clear_absence", "unreadable", "error"):
            return left_text, right_text, f"局部扩展识别状态={status}，未替换原文。"
        return left_text, right_text, ""

    note = (
        f"pair={pair_id} 的短侧已用局部截图重新识别，状态={status}，"
        f"置信度={confidence}，一致性={consistency}。"
        "以下短侧文本已替换为局部识别文本；仍只按可见文本判断。"
    )
    if side == "left":
        return repaired_text, right_text, note
    if side == "right":
        return left_text, repaired_text, note
    return left_text, right_text, note


def _extract_related_segment(big_text: str, small_clause: ClauseBlock) -> str:
    no = (small_clause.clause_no or "").strip()
    title = (small_clause.title or "").strip()
    needles = [n for n in (no, title, (small_clause.text or "")[:40]) if n]
    start = -1
    for needle in needles:
        idx = big_text.find(needle)
        if idx >= 0:
            start = max(0, idx - 60)
            break
    if start < 0:
        normalized_big = normalize_for_compare(big_text)
        probe = normalize_for_compare((small_clause.text or "")[:80])
        if probe and len(probe) >= 30:
            idx = normalized_big.find(probe)
            if idx >= 0:
                approx = min(len(big_text), idx)
                start = max(0, approx - 60)
    if start < 0:
        return ""

    end = min(len(big_text), start + 900)
    next_header = _find_next_clause_header(big_text, start + 80, end)
    if next_header > start:
        end = next_header
    return big_text[start:end].strip()


def _find_next_clause_header(text: str, start: int, end: int) -> int:
    import re

    pattern = re.compile(
        r"\n\s*(?:第[一二三四五六七八九十百]+条|附件[一二三四五六七八九十\d-]+|"
        r"\d{1,2}(?:\.\d{1,2}){0,2}|[（(]\d{1,2}[）)]|[一二三四五六七八九十]+[、.．])"
    )
    match = pattern.search(text, start, end)
    return match.start() if match else -1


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

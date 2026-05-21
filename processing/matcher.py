from __future__ import annotations
"""块级匹配 — 将左侧条款块与右侧条款块配对。

P1 增强：重复 clause_no 候选选择逻辑
当同一侧存在多个相同 clause_no/title 时（如目录条目 + 实际内容），
使用综合打分选出最合适的候选，避免目录条目错配。
"""

import logging
import re
from typing import Optional

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.utils.text_utils import (
    similarity, is_weak_clause_no, is_child_clause_no, get_parent_clause_no,
)

logger = logging.getLogger("pdf_compare")

_MATCH_THRESHOLD = 0.65
_HIGH_CONFIDENCE_THRESHOLD = 0.85

# 目录页关键词
_TOC_KEYWORDS = ["目录", "附件目录", "contents", "index", "附件清单", "附件列表"]
# 目录条目特征：文本极短且含页码数字
_TOC_ENTRY_MAX_LEN = 50


def _is_toc_like(clause: ClauseBlock) -> bool:
    """
    判断条款是否疑似目录条目。
    目录条目特征：文本极短（只有标题+页码），不含实质正文。
    """
    text = (clause.text or "").strip()
    if len(text) > _TOC_ENTRY_MAX_LEN:
        return False
    # 文本极短且以条款编号开头，后面只有数字（页码）
    if re.match(r'^[\w\-\.]+\s*[\d\s]*$', text):
        return True
    # 文本只有标题，没有任何句子结构
    if "。" not in text and "，" not in text and len(text) < 30:
        return True
    return False


def _is_ocr_source(clause: ClauseBlock) -> bool:
    """判断条款是否来自 OCR（扫描件）。"""
    if not clause.source_blocks:
        return False
    bid = clause.source_blocks[0]
    return "_ocr_" in bid or "_scl_" in bid


def _page_proximity_score(lc: ClauseBlock, rc: ClauseBlock) -> float:
    """
    页码接近度评分 0~1。
    两侧页码越接近，分数越高。
    用于在重复标题候选中优先选择页码相近的条款。
    """
    l_page = lc.page_start or 0
    r_page = rc.page_start or 0
    diff = abs(l_page - r_page)
    if diff == 0:
        return 1.0
    if diff <= 2:
        return 0.85
    if diff <= 5:
        return 0.70
    if diff <= 10:
        return 0.50
    if diff <= 20:
        return 0.30
    return 0.10


def _length_score(lc: ClauseBlock, rc: ClauseBlock) -> float:
    """
    文本长度合理性评分。
    两侧文本长度越接近，分数越高。
    极短文本（疑似目录条目或签章遮挡）会降低分数。
    注意：不能简单"长优先"，因为签章遮挡也会导致 OCR 文本短。
    """
    l_len = len((lc.text or "").strip())
    r_len = len((rc.text or "").strip())

    if l_len == 0 or r_len == 0:
        return 0.1

    # 长度比例：越接近 1.0 越好
    ratio = min(l_len, r_len) / max(l_len, r_len)

    # 如果一侧极短（< 30字），可能是目录条目或签章遮挡，轻微降分
    if min(l_len, r_len) < 30:
        ratio *= 0.8

    return round(ratio, 4)


def _score_pair_detailed(
    lc: ClauseBlock,
    rc: ClauseBlock,
) -> tuple[float, str, dict]:
    """
    综合评分，返回 (score, match_type, score_breakdown)。
    score_breakdown 用于诊断输出。

    特殊规则：当一侧文本极短（疑似签章遮挡）但标题高度相似时，
    强制给出较高分数并配对，避免因签章遮挡导致漏配。
    """
    l_no = (lc.clause_no or "").strip()
    r_no = (rc.clause_no or "").strip()

    title_score = similarity(lc.title or "", rc.title or "")
    l_text = (lc.text or "")[:300]
    r_text = (rc.text or "")[:300]
    text_score = similarity(l_text, r_text)
    page_prox = _page_proximity_score(lc, rc)
    length_sc = _length_score(lc, rc)

    # 目录项惩罚
    toc_penalty = 0.0
    if _is_toc_like(lc):
        toc_penalty = 0.20
    elif _is_toc_like(rc):
        toc_penalty = 0.20

    # OCR 置信度加权
    l_conf = lc.confidence if lc.confidence is not None else 0.8
    r_conf = rc.confidence if rc.confidence is not None else 0.8
    conf_weight = (l_conf + r_conf) / 2.0

    # ── 텍스트 극단적으로 짧은 경우 강제 매칭 ──────────────────────
    # 一侧文本极短（< 30字）但标题/编号高度相似时，
    # 强制给出 0.72 的基础分，确保能配对，不因文本相似度低而漏配。
    l_len = len((lc.text or "").strip())
    r_len = len((rc.text or "").strip())
    one_side_very_short = (l_len < 30 or r_len < 30)
    title_or_no_match = (
        title_score >= 0.85
        or (l_no and r_no and l_no == r_no and not is_weak_clause_no(l_no))
    )

    if one_side_very_short and title_or_no_match and not _is_toc_like(lc) and not _is_toc_like(rc):
        forced_score = max(0.72, title_score * 0.8)
        breakdown = {
            "title_score": round(title_score, 4),
            "text_similarity": round(text_score, 4),
            "page_proximity_score": round(page_prox, 4),
            "length_score": round(length_sc, 4),
            "toc_penalty": 0.0,
            "conf_weight": round(conf_weight, 4),
            "base_score": round(forced_score, 4),
            "final_score": round(forced_score, 4),
            "forced_by": "one_side_very_short",
        }
        return forced_score, "title", breakdown
    # ─────────────────────────────────────────────────────────────

    # 基础分计算
    if title_score >= 0.90:
        base_score = title_score
        match_type = "title"
    elif l_no and r_no and l_no == r_no:
        if not is_weak_clause_no(l_no):
            base_score = max(0.75, 0.4 * title_score + 0.5 * text_score + 0.2)
        else:
            base_score = 0.4 * title_score + 0.6 * text_score
        match_type = "clause_no"
    else:
        base_score = max(title_score * 0.4 + text_score * 0.6, text_score)
        match_type = "text"

    final_score = base_score * conf_weight - toc_penalty
    final_score = max(0.0, min(1.0, final_score))

    breakdown = {
        "title_score": round(title_score, 4),
        "text_similarity": round(text_score, 4),
        "page_proximity_score": round(page_prox, 4),
        "length_score": round(length_sc, 4),
        "toc_penalty": round(toc_penalty, 4),
        "conf_weight": round(conf_weight, 4),
        "base_score": round(base_score, 4),
        "final_score": round(final_score, 4),
    }

    return final_score, match_type, breakdown


def _score_pair(lc: ClauseBlock, rc: ClauseBlock) -> tuple[float, str]:
    """简化接口，只返回 score 和 match_type。"""
    score, mtype, _ = _score_pair_detailed(lc, rc)
    return score, mtype


def _score_to_confidence(score: float) -> float:
    if score >= 0.90:
        return 0.95
    if score >= 0.80:
        return 0.85
    if score >= 0.70:
        return 0.75
    if score >= 0.65:
        return 0.65
    return 0.50


def match_clause_blocks(
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    match_threshold: float = _MATCH_THRESHOLD,
    high_confidence_threshold: float = _HIGH_CONFIDENCE_THRESHOLD,
    alignment_hints: dict | None = None,
) -> tuple[list[MatchedPair], list[dict]]:
    """
    匹配左右两侧条款块，返回 (MatchedPair列表, 重复候选解析记录)。

    重复候选解析记录用于 match_diagnostics.json 的
    duplicate_clause_resolution_examples 字段。
    """
    pairs: list[MatchedPair] = []
    pair_counter = 0
    matched_right_ids: set[str] = set()
    resolution_examples: list[dict] = []

    # 预建左侧 clause_no -> [ClauseBlock] 索引，用于检测重复
    left_no_index: dict[str, list[ClauseBlock]] = {}
    for lc in left_clauses:
        no = (lc.clause_no or "").strip()
        if no:
            left_no_index.setdefault(no, []).append(lc)

    def _next_id() -> str:
        nonlocal pair_counter
        pair_counter += 1
        return f"pair_{pair_counter:03d}"

    # 第一轮：为每个左侧条款找最佳右侧匹配
    for lc in left_clauses:
        best_rc: ClauseBlock | None = None
        best_score = 0.0
        best_type = "text"

        for rc in right_clauses:
            if rc.clause_id in matched_right_ids:
                continue
            score, mtype = _score_pair(lc, rc)
            if score > best_score:
                best_score = score
                best_rc = rc
                best_type = mtype

        if best_rc is not None and best_score >= match_threshold:
            matched_right_ids.add(best_rc.clause_id)
            need_review = best_score < high_confidence_threshold
            if best_score < match_threshold + 0.1:
                best_type = "low_confidence"
                need_review = True
            match_conf = _score_to_confidence(best_score)
            pairs.append(MatchedPair(
                pair_id=_next_id(),
                left_clause_id=lc.clause_id,
                right_clause_id=best_rc.clause_id,
                match_type=best_type,
                match_score=round(best_score, 4),
                match_confidence=match_conf,
                need_human_review=need_review,
            ))
        else:
            pairs.append(MatchedPair(
                pair_id=_next_id(),
                left_clause_id=lc.clause_id,
                right_clause_id=None,
                match_type="missing_in_right",
                match_score=0.0,
                match_confidence=0.0,
                need_human_review=True,
            ))

    # 右侧多出的条款
    for rc in right_clauses:
        if rc.clause_id not in matched_right_ids:
            pairs.append(MatchedPair(
                pair_id=_next_id(),
                left_clause_id=None,
                right_clause_id=rc.clause_id,
                match_type="extra_in_right",
                match_score=0.0,
                match_confidence=0.0,
                need_human_review=True,
            ))

    # 第二轮：重复 clause_no 候选重新选择
    # 对于已匹配的 pair，检查左侧是否有重复 clause_no 候选，
    # 如果当前选中的是目录条目而存在更好的候选，重新选择。
    pairs, resolution_examples = _resolve_duplicate_candidates(
        pairs, left_clauses, right_clauses, left_no_index,
        match_threshold, high_confidence_threshold,
    )

    logger.info(
        f"块级匹配完成: {len(pairs)} 对，"
        f"匹配={sum(1 for p in pairs if p.match_type not in ('missing_in_right','extra_in_right'))}，"
        f"缺失={sum(1 for p in pairs if p.match_type=='missing_in_right')}，"
        f"新增={sum(1 for p in pairs if p.match_type=='extra_in_right')}，"
        f"重复候选重解析={len(resolution_examples)}"
    )
    return pairs, resolution_examples


def _resolve_duplicate_candidates(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    left_no_index: dict[str, list[ClauseBlock]],
    match_threshold: float,
    high_confidence_threshold: float,
) -> tuple[list[MatchedPair], list[dict]]:
    """
    对存在重复 clause_no 的匹配对，重新评估是否选错了候选。

    策略：
    1. 找出左侧有重复 clause_no 的匹配对
    2. 对每个 right_clause，在所有同 clause_no 的左侧候选中用综合打分重新选择
    3. 综合打分加入页码接近度和目录惩罚
    4. 如果重新选择结果不同，更新 pair 并记录到 resolution_examples
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}

    # 找出左侧有重复 clause_no 的编号
    duplicate_nos = {no for no, lst in left_no_index.items() if len(lst) > 1}
    if not duplicate_nos:
        return pairs, []

    resolution_examples: list[dict] = []

    # 建立 pair_id -> pair 的可变映射
    pair_map = {p.pair_id: p for p in pairs}

    # 对每个已匹配的 pair，检查左侧是否是重复 clause_no 中的一个
    for pair in list(pairs):
        if pair.match_type in ("extra_in_right", "missing_in_right"):
            continue

        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        if not lc or not rc:
            continue

        l_no = (lc.clause_no or "").strip()
        if l_no not in duplicate_nos:
            continue

        # 找出所有同 clause_no 的左侧候选
        candidates = left_no_index[l_no]
        if len(candidates) <= 1:
            continue

        # 对每个候选打综合分（加入页码接近度）
        scored: list[tuple[float, ClauseBlock, dict]] = []
        for cand in candidates:
            base_score, mtype, breakdown = _score_pair_detailed(cand, rc)
            # 页码接近度作为额外加成（权重 0.15）
            page_bonus = _page_proximity_score(cand, rc) * 0.15
            combined = base_score + page_bonus
            combined = min(1.0, combined)
            breakdown["page_bonus"] = round(page_bonus, 4)
            breakdown["combined_with_page"] = round(combined, 4)
            scored.append((combined, cand, breakdown))

        scored.sort(key=lambda x: -x[0])
        best_score, best_cand, best_breakdown = scored[0]

        # 如果最佳候选不是当前选中的，且分数差距超过阈值，重新选择
        if best_cand.clause_id != lc.clause_id and best_score > 0:
            current_score, _, current_breakdown = _score_pair_detailed(lc, rc)
            current_breakdown["page_bonus"] = round(_page_proximity_score(lc, rc) * 0.15, 4)
            current_combined = current_score + current_breakdown["page_bonus"]
            current_breakdown["combined_with_page"] = round(current_combined, 4)

            # 只有当新候选明显更好时才替换（差距 > 0.05）
            if best_score - current_combined > 0.05:
                logger.info(
                    f"重复候选重解析: {l_no} | "
                    f"原选 {lc.clause_id}(p{lc.page_start}) score={current_combined:.3f} "
                    f"-> 新选 {best_cand.clause_id}(p{best_cand.page_start}) score={best_score:.3f}"
                )

                # 记录诊断
                resolution_examples.append({
                    "target_clause_id": rc.clause_id,
                    "target_clause_no": rc.clause_no,
                    "target_page": rc.page_start,
                    "chosen_candidate_id": best_cand.clause_id,
                    "chosen_page": best_cand.page_start,
                    "chosen_is_toc_like": _is_toc_like(best_cand),
                    "chosen_score_breakdown": best_breakdown,
                    "rejected_candidate_id": lc.clause_id,
                    "rejected_page": lc.page_start,
                    "rejected_is_toc_like": _is_toc_like(lc),
                    "rejected_score_breakdown": current_breakdown,
                    "reason": (
                        "目录条目惩罚+页码接近度" if _is_toc_like(lc)
                        else "页码接近度更优"
                    ),
                })

                # 更新 pair：将当前 pair 的 left_clause_id 改为新候选
                new_match_conf = _score_to_confidence(best_score)
                pair_map[pair.pair_id] = MatchedPair(
                    pair_id=pair.pair_id,
                    left_clause_id=best_cand.clause_id,
                    right_clause_id=pair.right_clause_id,
                    match_type=pair.match_type,
                    match_score=round(best_score, 4),
                    match_confidence=new_match_conf,
                    need_human_review=best_score < high_confidence_threshold,
                )

                # 原来的左侧候选（目录条目）变为 missing_in_right
                # 找到原来 lc 对应的 pair（如果有），改为 missing
                for other_pair in pairs:
                    if (other_pair.left_clause_id == lc.clause_id
                            and other_pair.pair_id != pair.pair_id):
                        # 已经有其他 pair 用了这个 lc，不需要处理
                        break
                else:
                    # lc 没有其他 pair，它现在变成 missing_in_right
                    # 但不新增 pair，只记录诊断，避免重复计数
                    pass

    updated_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    return updated_pairs, resolution_examples

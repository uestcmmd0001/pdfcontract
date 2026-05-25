from __future__ import annotations
"""块级匹配 — 将左侧条款块与右侧条款块配对。

P1 增强：
- 重复 clause_no 候选选择逻辑（目录条目防错配）
- 弱编号上下文约束（P1A-3）
- block_role 保护（appendix_toc vs appendix_body）
"""

import logging
import re
from typing import Optional

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.utils.text_utils import (
    similarity, normalize_for_compare,
    is_weak_clause_no, is_child_clause_no, get_parent_clause_no,
)

logger = logging.getLogger("pdf_compare")

_MATCH_THRESHOLD = 0.65
_HIGH_CONFIDENCE_THRESHOLD = 0.85

_TOC_KEYWORDS = ["目录", "附件目录", "contents", "index", "附件清单", "附件列表"]
_TOC_ENTRY_MAX_LEN = 50
_HIGH_TEXT_SIMILARITY = 0.90
_NEAR_PAGE_THRESHOLD = 2

# 顶层分部编号，比较 clause_path 时忽略
_TOP_LEVEL_PART_RE = re.compile(r'^第[一二三四五六七八九十百]+部分$')


# ── 弱编号判断 ────────────────────────────────────────────────────────────────

def _is_weak_no(clause_no: str) -> bool:
    """
    判断是否是弱编号（在合同不同章节高频重复，不能单独作为强锚点）。

    弱编号：
    - 纯小整数：1~9
    - 中文小节：一、二、三...十
    - 括号编号：(1)、(2)、（1）、（2）等
    """
    no = (clause_no or "").strip()
    if not no:
        return False
    # 括号编号
    if re.match(r'^[（(]\d{1,2}[）)]$', no):
        return True
    # 纯小整数 1~9
    if re.match(r'^\d+$', no) and int(no) < 10:
        return True
    # 中文小节（一~十）
    if re.match(r'^[一二三四五六七八九十]+$', no):
        return True
    return False


# ── 上下文评分 ────────────────────────────────────────────────────────────────

def _effective_path(path: list[str]) -> list[str]:
    """去掉顶层分部（第X部分），只保留有效的章节+条款路径。"""
    return [s for s in path if not _TOP_LEVEL_PART_RE.match(s)]


def _context_score(lc: ClauseBlock, rc: ClauseBlock) -> float:
    """
    计算两侧条款的上下文相似度，范围 0~1。

    策略：
    1. 取两侧 clause_path 去掉顶层分部后的有效路径
    2. 比较最后 N 个父级节点的重叠程度
    3. 路径越相似，分数越高

    用于弱编号匹配时的上下文约束。
    """
    l_path = _effective_path(getattr(lc, 'clause_path', []) or [])
    r_path = _effective_path(getattr(rc, 'clause_path', []) or [])

    # 去掉末尾的自身编号（只比较父级上下文）
    l_ctx = l_path[:-1] if l_path else []
    r_ctx = r_path[:-1] if r_path else []

    if not l_ctx and not r_ctx:
        return 0.5  # 都没有上下文，中性分

    if not l_ctx or not r_ctx:
        return 0.3  # 一侧没有上下文，低分

    # 取最后 3 个父级节点比较
    l_tail = l_ctx[-3:]
    r_tail = r_ctx[-3:]

    # 计算重叠：两个列表的公共元素数 / 最大长度
    l_set = set(l_tail)
    r_set = set(r_tail)
    overlap = len(l_set & r_set)
    max_len = max(len(l_tail), len(r_tail))

    if max_len == 0:
        return 0.5

    # 基础重叠分
    overlap_ratio = overlap / max_len

    # 额外奖励：最近的父级（最后一个）完全一致
    if l_tail and r_tail and l_tail[-1] == r_tail[-1]:
        overlap_ratio = min(1.0, overlap_ratio + 0.2)

    return round(overlap_ratio, 4)


# ── block_role 保护 ───────────────────────────────────────────────────────────

def _role_penalty(lc: ClauseBlock, rc: ClauseBlock) -> tuple[float, Optional[str]]:
    """
    根据 block_role 计算惩罚分和原因。

    返回 (penalty, reason)：
    - appendix_toc vs appendix_body：惩罚 0.15，标记 possible_toc_body_mismatch
    - 其他：无惩罚
    """
    l_role = getattr(lc, 'block_role', None) or "unknown"
    r_role = getattr(rc, 'block_role', None) or "unknown"

    if {l_role, r_role} == {"appendix_toc", "appendix_body"}:
        return 0.15, "possible_toc_body_mismatch"

    return 0.0, None


def _canonical_clause_no(clause_no: str) -> str:
    """Normalize harmless numbering variants for matcher comparisons."""
    no = (clause_no or "").strip()
    return (
        no.replace("（", "(")
        .replace("）", ")")
        .rstrip("、．. ")
    )


def _same_clause_no(l_no: str, r_no: str) -> bool:
    return bool(l_no and r_no and _canonical_clause_no(l_no) == _canonical_clause_no(r_no))


def _is_toc_like(clause: ClauseBlock) -> bool:
    text = (clause.text or "").strip()
    title = (clause.title or "").strip()
    if len(text) > _TOC_ENTRY_MAX_LEN:
        return False

    # Explicit table-of-contents headings are safe to treat as TOC-like.
    if any(kw in text or kw in title for kw in _TOC_KEYWORDS):
        return True

    # Real TOC entries usually contain dot leaders or a trailing page number.
    if re.search(r'(?:\.{2,}|…{2,}|·{2,})\s*\d+\s*$', text):
        return True

    if re.search(r'\s{2,}\d+\s*$', text) and not re.match(r'^\d+[\.、]', text):
        return True

    return False


def _is_ocr_source(clause: ClauseBlock) -> bool:
    if not clause.source_blocks:
        return False
    bid = clause.source_blocks[0]
    return "_ocr_" in bid or "_scl_" in bid


def _page_proximity_score(lc: ClauseBlock, rc: ClauseBlock) -> float:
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
    l_len = len((lc.text or "").strip())
    r_len = len((rc.text or "").strip())
    if l_len == 0 or r_len == 0:
        return 0.1
    ratio = min(l_len, r_len) / max(l_len, r_len)
    if min(l_len, r_len) < 30:
        ratio *= 0.8
    return round(ratio, 4)


def _is_near_page(lc: ClauseBlock, rc: ClauseBlock, threshold: int = _NEAR_PAGE_THRESHOLD) -> bool:
    l_page = lc.page_start or 0
    r_page = rc.page_start or 0
    if not l_page or not r_page:
        return False
    return abs(l_page - r_page) <= threshold


# ── 综合评分 ──────────────────────────────────────────────────────────────────

def _score_pair_detailed(
    lc: ClauseBlock,
    rc: ClauseBlock,
    context_stats: Optional[dict] = None,
) -> tuple[float, str, dict]:
    """
    综合评分，返回 (score, match_type, score_breakdown)。

    P1A-3 新增：
    - 弱编号上下文约束（context_score）
    - block_role 保护（role_penalty）
    """
    l_no = (lc.clause_no or "").strip()
    r_no = (rc.clause_no or "").strip()
    same_no = _same_clause_no(l_no, r_no)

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

    # block_role 保护
    role_pen, role_reason = _role_penalty(lc, rc)

    # OCR 置信度加权
    l_conf = lc.confidence if lc.confidence is not None else 0.8
    r_conf = rc.confidence if rc.confidence is not None else 0.8
    conf_weight = (l_conf + r_conf) / 2.0

    # If nearby clauses have the same number and near-identical visible text,
    # treat them as a strong match. This prevents true counterparts from being
    # pushed below threshold by weak titles, OCR confidence, or TOC heuristics.
    if same_no and _is_near_page(lc, rc) and text_score >= _HIGH_TEXT_SIMILARITY and not role_reason:
        forced_score = max(_HIGH_TEXT_SIMILARITY, text_score * 0.95)
        breakdown = {
            "title_score": round(title_score, 4),
            "text_similarity": round(text_score, 4),
            "page_proximity_score": round(page_prox, 4),
            "length_score": round(length_sc, 4),
            "toc_penalty": 0.0,
            "role_penalty": 0.0,
            "role_reason": None,
            "conf_weight": round(conf_weight, 4),
            "base_score": round(forced_score, 4),
            "context_score": None,
            "context_adjustment": 0.0,
            "context_reason": None,
            "final_score": round(forced_score, 4),
            "forced_by": "same_no_near_page_high_text_similarity",
        }
        return forced_score, "clause_no", breakdown

    # 签章遮挡强制配对
    l_len = len((lc.text or "").strip())
    r_len = len((rc.text or "").strip())
    one_side_very_short = (l_len < 30 or r_len < 30)
    title_or_no_match = (
        title_score >= 0.85
        or (same_no and not is_weak_clause_no(_canonical_clause_no(l_no)))
    )

    if one_side_very_short and title_or_no_match and not _is_toc_like(lc) and not _is_toc_like(rc):
        forced_score = max(0.72, title_score * 0.8)
        forced_score = max(0.0, forced_score - role_pen)
        breakdown = {
            "title_score": round(title_score, 4),
            "text_similarity": round(text_score, 4),
            "page_proximity_score": round(page_prox, 4),
            "length_score": round(length_sc, 4),
            "toc_penalty": 0.0,
            "role_penalty": round(role_pen, 4),
            "conf_weight": round(conf_weight, 4),
            "base_score": round(forced_score, 4),
            "final_score": round(forced_score, 4),
            "forced_by": "one_side_very_short",
        }
        return forced_score, "title", breakdown

    # 基础分计算
    if title_score >= 0.90:
        base_score = title_score
        match_type = "title"
    elif same_no:
        if not is_weak_clause_no(_canonical_clause_no(l_no)):
            base_score = max(0.75, 0.4 * title_score + 0.5 * text_score + 0.2)
        else:
            base_score = 0.4 * title_score + 0.6 * text_score
        match_type = "clause_no"
    else:
        base_score = max(title_score * 0.4 + text_score * 0.6, text_score)
        match_type = "text"

    # ── P1A-3：弱编号上下文约束 ──────────────────────────────────────
    ctx_score = None
    ctx_adjustment = 0.0
    ctx_reason = None

    both_weak = _is_weak_no(l_no) and _is_weak_no(r_no)
    either_weak = _is_weak_no(l_no) or _is_weak_no(r_no)

    if either_weak:
        ctx_score = _context_score(lc, rc)

        if ctx_score >= 0.8:
            ctx_adjustment = +0.05
            ctx_reason = "weak_context_boosted"
            if context_stats is not None:
                context_stats["candidate_boosted"] = context_stats.get("candidate_boosted", 0) + 1
        elif ctx_score >= 0.5:
            ctx_reason = "weak_context_ok"
            if context_stats is not None:
                context_stats["candidate_checked"] = context_stats.get("candidate_checked", 0) + 1
        else:
            ctx_adjustment = -0.15
            ctx_reason = "weak_context_downgraded"
            if context_stats is not None:
                context_stats["candidate_downgraded"] = context_stats.get("candidate_downgraded", 0) + 1
    # ─────────────────────────────────────────────────────────────────

    final_score = base_score * conf_weight - toc_penalty - role_pen + ctx_adjustment
    final_score = max(0.0, min(1.0, final_score))

    breakdown = {
        "title_score": round(title_score, 4),
        "text_similarity": round(text_score, 4),
        "page_proximity_score": round(page_prox, 4),
        "length_score": round(length_sc, 4),
        "toc_penalty": round(toc_penalty, 4),
        "role_penalty": round(role_pen, 4),
        "role_reason": role_reason,
        "conf_weight": round(conf_weight, 4),
        "base_score": round(base_score, 4),
        "context_score": round(ctx_score, 4) if ctx_score is not None else None,
        "context_adjustment": round(ctx_adjustment, 4),
        "context_reason": ctx_reason,
        "final_score": round(final_score, 4),
    }

    return final_score, match_type, breakdown


def _score_pair(lc: ClauseBlock, rc: ClauseBlock,
                context_stats: Optional[dict] = None) -> tuple[float, str]:
    score, mtype, _ = _score_pair_detailed(lc, rc, context_stats)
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
    匹配左右两侧条款块，返回 (MatchedPair列表, 重复候选解析记录+上下文诊断)。
    """
    pairs: list[MatchedPair] = []
    pair_counter = 0
    matched_right_ids: set[str] = set()
    resolution_examples: list[dict] = []

    # 上下文约束诊断计数器
    context_stats: dict = {
        "candidate_checked": 0,       # 候选对级别：弱编号被检查次数
        "candidate_boosted": 0,        # 候选对级别：升分次数
        "candidate_downgraded": 0,     # 候选对级别：降分次数
        "candidate_role_mismatch": 0,  # 候选对级别：role 不匹配次数
        # final-pair 级别（最终选中的匹配对）
        "final_boosted": 0,
        "final_downgraded": 0,
        "final_role_mismatch": 0,
        "rejected": 0,                 # 因降分低于阈值被拒绝的左侧条款数
        "examples": [],                # final-pair 级别的调整示例
        "rejected_examples": [],       # 被拒绝的候选详情
        "role_mismatch_examples": [],  # role 不匹配的最终匹配对示例
    }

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
        best_breakdown: dict = {}

        for rc in right_clauses:
            if rc.clause_id in matched_right_ids:
                continue
            score, mtype, breakdown = _score_pair_detailed(lc, rc, context_stats)

            # 统计 role_mismatch（候选对级别）
            if breakdown.get("role_reason"):
                context_stats["candidate_role_mismatch"] = context_stats.get("candidate_role_mismatch", 0) + 1

            if score > best_score:
                best_score = score
                best_rc = rc
                best_type = mtype
                best_breakdown = breakdown

        # ── final-pair 级别诊断 ──────────────────────────────────────
        if best_rc:
            lc_no = (lc.clause_no or "").strip()
            rc_no = (best_rc.clause_no or "").strip()
            ctx_reason = best_breakdown.get("context_reason")
            role_reason = best_breakdown.get("role_reason")

            # final-pair 弱编号调整示例（最多20条）
            if ctx_reason and (ctx_reason != "weak_context_ok") and len(context_stats["examples"]) < 20:
                if _is_weak_no(lc_no) or _is_weak_no(rc_no):
                    context_stats["examples"].append({
                        "left_clause_id": lc.clause_id,
                        "right_clause_id": best_rc.clause_id,
                        "left_page": lc.page_start,
                        "right_page": best_rc.page_start,
                        "left_clause_no": lc_no,
                        "right_clause_no": rc_no,
                        "left_clause_path": getattr(lc, 'clause_path', []),
                        "right_clause_path": getattr(best_rc, 'clause_path', []),
                        "context_score": best_breakdown.get("context_score"),
                        "old_base_score": best_breakdown.get("base_score"),
                        "new_final_score": best_breakdown.get("final_score"),
                        "reason": ctx_reason,
                        "left_text_preview": (lc.text or "")[:80],
                        "right_text_preview": (best_rc.text or "")[:80],
                    })

            # final-pair role_mismatch 示例（最多20条）
            if role_reason and len(context_stats["role_mismatch_examples"]) < 20:
                context_stats["role_mismatch_examples"].append({
                    "left_clause_id": lc.clause_id,
                    "right_clause_id": best_rc.clause_id,
                    "left_page": lc.page_start,
                    "right_page": best_rc.page_start,
                    "left_clause_no": lc_no,
                    "right_clause_no": rc_no,
                    "left_block_role": getattr(lc, 'block_role', None),
                    "right_block_role": getattr(best_rc, 'block_role', None),
                    "role_reason": role_reason,
                    "old_base_score": best_breakdown.get("base_score"),
                    "new_final_score": best_breakdown.get("final_score"),
                    "left_text_preview": (lc.text or "")[:80],
                    "right_text_preview": (best_rc.text or "")[:80],
                })

        if best_rc is not None and best_score >= match_threshold:
            matched_right_ids.add(best_rc.clause_id)
            need_review = best_score < high_confidence_threshold
            if best_score < match_threshold + 0.1:
                best_type = "low_confidence"
                need_review = True
            # role_mismatch 强制 need_human_review
            if best_breakdown.get("role_reason") == "possible_toc_body_mismatch":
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
            if best_rc is not None and best_score < match_threshold:
                lc_no = (lc.clause_no or "").strip()
                rc_no = (best_rc.clause_no or "").strip()
                if _is_weak_no(lc_no) and best_breakdown.get("context_reason") == "weak_context_downgraded":
                    context_stats["rejected"] = context_stats.get("rejected", 0) + 1
                    # 记录 rejected 详情
                    if len(context_stats["rejected_examples"]) < 20:
                        context_stats["rejected_examples"].append({
                            "left_clause_id": lc.clause_id,
                            "right_clause_id": best_rc.clause_id,
                            "left_page": lc.page_start,
                            "right_page": best_rc.page_start,
                            "left_clause_no": lc_no,
                            "right_clause_no": rc_no,
                            "left_clause_path": getattr(lc, 'clause_path', []),
                            "right_clause_path": getattr(best_rc, 'clause_path', []),
                            "context_score": best_breakdown.get("context_score"),
                            "old_base_score": best_breakdown.get("base_score"),
                            "new_final_score": best_breakdown.get("final_score"),
                            "left_text_preview": (lc.text or "")[:80],
                            "right_text_preview": (best_rc.text or "")[:80],
                            "reason": "rejected_by_weak_context_downgrade",
                        })
            pairs.append(MatchedPair(
                pair_id=_next_id(),
                left_clause_id=lc.clause_id,
                right_clause_id=None,
                match_type="missing_in_right",
                match_score=0.0,
                match_confidence=0.0,
                need_human_review=True,
            ))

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

    # 第二轮：重复候选重解析
    pairs, resolution_examples = _resolve_duplicate_candidates(
        pairs, left_clauses, right_clauses, left_no_index,
        match_threshold, high_confidence_threshold,
    )

    # 第三轮：父子粒度归并
    pairs, merge_stats = _merge_parent_children(
        pairs, left_clauses, right_clauses, match_threshold,
    )

    # 第四轮：弱编号局部匹配
    # 对仍然 missing 的弱编号条款，只在同一父路径下的 extra 条款里找匹配
    pairs, weak_local_stats = _match_weak_locally(
        pairs, left_clauses, right_clauses, match_threshold,
    )

    # 第五轮：已匹配父块覆盖 missing/extra 子条款
    pairs, covered_stats = _repair_covered_by_parent(
        pairs, left_clauses, right_clauses,
    )

    # 把上下文诊断合并进 resolution_examples（供 match_diagnostics 使用）
    combined_diag = resolution_examples + [
        {"__context_stats__": context_stats},
        {"__merge_stats__": merge_stats},
        {"__weak_local_stats__": weak_local_stats},
        {"__covered_by_parent_stats__": covered_stats},
    ]

    logger.info(
        f"块级匹配完成: {len(pairs)} 对，"
        f"匹配={sum(1 for p in pairs if p.match_type not in ('missing_in_right','extra_in_right'))}，"
        f"缺失={sum(1 for p in pairs if p.match_type=='missing_in_right')}，"
        f"新增={sum(1 for p in pairs if p.match_type=='extra_in_right')}，"
        f"父子归并={merge_stats.get('merged_count', 0)}，"
        f"弱编号局部匹配={weak_local_stats.get('matched_count', 0)}，"
        f"父块覆盖={covered_stats.get('covered_count', 0)}"
    )
    return pairs, combined_diag


def _resolve_duplicate_candidates(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    left_no_index: dict[str, list[ClauseBlock]],
    match_threshold: float,
    high_confidence_threshold: float,
) -> tuple[list[MatchedPair], list[dict]]:
    """对存在重复 clause_no 的匹配对，重新评估是否选错了候选。"""
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}

    duplicate_nos = {no for no, lst in left_no_index.items() if len(lst) > 1}
    if not duplicate_nos:
        return pairs, []

    resolution_examples: list[dict] = []
    pair_map = {p.pair_id: p for p in pairs}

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

        candidates = left_no_index[l_no]
        if len(candidates) <= 1:
            continue

        scored: list[tuple[float, ClauseBlock, dict]] = []
        for cand in candidates:
            base_score, mtype, breakdown = _score_pair_detailed(cand, rc)
            page_bonus = _page_proximity_score(cand, rc) * 0.15
            combined = min(1.0, base_score + page_bonus)
            breakdown["page_bonus"] = round(page_bonus, 4)
            breakdown["combined_with_page"] = round(combined, 4)
            scored.append((combined, cand, breakdown))

        scored.sort(key=lambda x: -x[0])
        best_score, best_cand, best_breakdown = scored[0]

        if best_cand.clause_id != lc.clause_id and best_score > 0:
            current_score, _, current_breakdown = _score_pair_detailed(lc, rc)
            current_breakdown["page_bonus"] = round(_page_proximity_score(lc, rc) * 0.15, 4)
            current_combined = current_score + current_breakdown["page_bonus"]
            current_breakdown["combined_with_page"] = round(current_combined, 4)

            if best_score - current_combined > 0.05:
                logger.info(
                    f"重复候选重解析: {l_no} | "
                    f"原选 {lc.clause_id}(p{lc.page_start}) score={current_combined:.3f} "
                    f"-> 新选 {best_cand.clause_id}(p{best_cand.page_start}) score={best_score:.3f}"
                )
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
                    "reason": "目录条目惩罚+页码接近度" if _is_toc_like(lc) else "页码接近度更优",
                })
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

    updated_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    return updated_pairs, resolution_examples


logger = logging.getLogger("pdf_compare")

_MATCH_THRESHOLD = 0.65
_HIGH_CONFIDENCE_THRESHOLD = 0.85

# 目录页关键词


def _merge_parent_children(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    match_threshold: float,
) -> tuple[list[MatchedPair], dict]:
    """
    第三轮：父子粒度归并。

    处理两种情况：
    A. left 是父条款（如 11），right 有多个子条款（11.1/11.2/11.3）→ 合并 right 子条款后与 left 匹配
    B. right 是父条款（如 11），left 有多个子条款（11.1/11.2/11.3）→ 合并 left 子条款后与 right 匹配

    只处理 block_role=body_clause 的条款，不处理 table/signature/appendix_body/appendix_toc。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}

    # 建立 parent_no -> [ClauseBlock] 索引（两侧各一个）
    def _build_parent_index(clauses: list[ClauseBlock]) -> dict[str, list[ClauseBlock]]:
        idx: dict[str, list[ClauseBlock]] = {}
        for c in clauses:
            pno = (getattr(c, 'parent_no', None) or "").strip()
            if pno:
                idx.setdefault(pno, []).append(c)
        return idx

    left_parent_idx = _build_parent_index(left_clauses)
    right_parent_idx = _build_parent_index(right_clauses)

    # 找出当前 missing/extra 的 clause_id 集合
    missing_left_ids = {p.left_clause_id for p in pairs if p.match_type == "missing_in_right" and p.left_clause_id}
    extra_right_ids = {p.right_clause_id for p in pairs if p.match_type == "extra_in_right" and p.right_clause_id}

    merge_stats = {"merged_count": 0, "examples": []}
    pair_map = {p.pair_id: p for p in pairs}
    absorbed_left_ids: set[str] = set()
    absorbed_right_ids: set[str] = set()

    def _is_body(clause: Optional[ClauseBlock]) -> bool:
        if not clause:
            return False
        role = getattr(clause, 'block_role', None) or "unknown"
        return role in ("body_clause", "unknown")

    def _merge_clauses(clauses: list[ClauseBlock]) -> ClauseBlock:
        """把多个子条款合并成一个临时候选。"""
        clauses = sorted(clauses, key=lambda c: (c.page_start, c.clause_id))
        merged_text = "\n".join(c.text or "" for c in clauses)
        return ClauseBlock(
            clause_id="__merged__",
            source_file=clauses[0].source_file,
            clause_no=clauses[0].clause_no,
            title=clauses[0].title,
            text=merged_text,
            source_blocks=[bid for c in clauses for bid in c.source_blocks],
            page_start=clauses[0].page_start,
            page_end=clauses[-1].page_end,
            bbox_list=[b for c in clauses for b in c.bbox_list],
            anchor_type=clauses[0].anchor_type,
            confidence=min(c.confidence or 0.8 for c in clauses),
            parent_no=getattr(clauses[0], 'parent_no', None),
            clause_path=getattr(clauses[0], 'clause_path', []),
            block_role=clauses[0].block_role,
        )

    # ── 情况A：left missing，right 有子条款 ──────────────────────
    for pair in list(pairs):
        if pair.match_type != "missing_in_right" or not pair.left_clause_id:
            continue
        lc = left_map.get(pair.left_clause_id)
        if not lc or not _is_body(lc):
            continue
        l_no = (lc.clause_no or "").strip()
        if not l_no:
            continue

        # 找 right 中 parent_no == l_no 的子条款（且都是 extra_in_right）
        children = [
            c for c in right_parent_idx.get(l_no, [])
            if c.clause_id in extra_right_ids
            and c.clause_id not in absorbed_right_ids
            and _is_body(c)
        ]
        if len(children) < 1:
            continue

        # 合并子条款，计算与 left 的相似度
        merged_rc = _merge_clauses(children)
        score, mtype, _ = _score_pair_detailed(lc, merged_rc)

        # 特殊情况：左侧父条款只有标题（文本极短），子条款有正文
        # 此时文本相似度很低，但编号关系明确，直接用编号关系判断
        lc_text_len = len((lc.text or "").strip())
        if score < match_threshold and lc_text_len < 50 and lc.clause_no:
            all_children_match = all(
                (getattr(c, 'parent_no', None) or "").strip() == l_no
                for c in children
            )
            if all_children_match:
                score = 0.70  # 编号关系明确，给保守固定分数

        if score >= match_threshold:
            # 生成一对多匹配
            child_ids = [c.clause_id for c in children]
            for cid in child_ids:
                absorbed_right_ids.add(cid)

            pair_map[pair.pair_id] = MatchedPair(
                pair_id=pair.pair_id,
                left_clause_id=lc.clause_id,
                right_clause_id=children[0].clause_id,  # 主代表
                match_type="parent_to_children",
                match_score=round(score, 4),
                match_confidence=_score_to_confidence(score),
                need_human_review=score < 0.85,
                right_extra_clause_ids=child_ids[1:] if len(child_ids) > 1 else None,
            )
            merge_stats["merged_count"] += 1
            if len(merge_stats["examples"]) < 10:
                merge_stats["examples"].append({
                    "direction": "left_parent_to_right_children",
                    "left_clause_id": lc.clause_id,
                    "left_clause_no": l_no,
                    "left_page": lc.page_start,
                    "right_child_ids": child_ids,
                    "right_child_nos": [c.clause_no for c in children],
                    "score": round(score, 4),
                    "left_text_preview": (lc.text or "")[:60],
                    "merged_right_preview": (merged_rc.text or "")[:60],
                })

    # ── 情况B：right extra，left 有子条款 ──────────────────────
    for pair in list(pairs):
        if pair.match_type != "extra_in_right" or not pair.right_clause_id:
            continue
        rc = right_map.get(pair.right_clause_id)
        if not rc or not _is_body(rc) or rc.clause_id in absorbed_right_ids:
            continue
        r_no = (rc.clause_no or "").strip()
        if not r_no:
            continue

        # 找 left 中 parent_no == r_no 的子条款（且都是 missing_in_right）
        children = [
            c for c in left_parent_idx.get(r_no, [])
            if c.clause_id in missing_left_ids
            and c.clause_id not in absorbed_left_ids
            and _is_body(c)
        ]
        if len(children) < 1:
            continue

        merged_lc = _merge_clauses(children)
        score, mtype, _ = _score_pair_detailed(merged_lc, rc)

        if score >= match_threshold:
            child_ids = [c.clause_id for c in children]
            for cid in child_ids:
                absorbed_left_ids.add(cid)

            # 找到 rc 对应的 extra pair，更新它
            for p in pairs:
                if p.right_clause_id == rc.clause_id and p.match_type == "extra_in_right":
                    pair_map[p.pair_id] = MatchedPair(
                        pair_id=p.pair_id,
                        left_clause_id=children[0].clause_id,
                        right_clause_id=rc.clause_id,
                        match_type="children_to_parent",
                        match_score=round(score, 4),
                        match_confidence=_score_to_confidence(score),
                        need_human_review=score < 0.85,
                        left_extra_clause_ids=child_ids[1:] if len(child_ids) > 1 else None,
                    )
                    break

            merge_stats["merged_count"] += 1
            if len(merge_stats["examples"]) < 10:
                merge_stats["examples"].append({
                    "direction": "right_parent_to_left_children",
                    "right_clause_id": rc.clause_id,
                    "right_clause_no": r_no,
                    "right_page": rc.page_start,
                    "left_child_ids": child_ids,
                    "left_child_nos": [c.clause_no for c in children],
                    "score": round(score, 4),
                    "right_text_preview": (rc.text or "")[:60],
                    "merged_left_preview": (merged_lc.text or "")[:60],
                })

    # 重建 pairs：移除被吸收的 missing/extra
    new_pairs = []
    for p in pairs:
        if p.match_type == "extra_in_right" and p.right_clause_id in absorbed_right_ids:
            continue
        if p.match_type == "missing_in_right" and p.left_clause_id in absorbed_left_ids:
            continue
        new_pairs.append(pair_map.get(p.pair_id, p))

    if merge_stats["merged_count"]:
        logger.info(f"父子粒度归并: {merge_stats['merged_count']} 组")

    return new_pairs, merge_stats


def _parent_path(clause: ClauseBlock) -> list[str]:
    """
    取条款的父路径（clause_path 去掉末尾自身编号，再去掉顶层分部）。
    用于判断两个弱编号是否在同一父条款下。
    """
    path = getattr(clause, 'clause_path', []) or []
    # 去掉末尾自身编号
    if path and path[-1] == (clause.clause_no or "").strip():
        path = path[:-1]
    # 去掉顶层分部（第X部分）
    import re
    path = [s for s in path if not re.match(r'^第[一二三四五六七八九十百]+部分$', s)]
    return path


def _match_weak_locally(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    match_threshold: float,
) -> tuple[list[MatchedPair], dict]:
    """
    第四轮：弱编号局部匹配。

    对仍然 missing 的弱编号左侧条款，只在同一父路径下的 extra 右侧条款里找匹配。
    不参与全局竞争，彻底消除跨章节错配。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}

    missing_pairs = {p.pair_id: p for p in pairs if p.match_type == "missing_in_right" and p.left_clause_id}
    extra_pairs = {p.pair_id: p for p in pairs if p.match_type == "extra_in_right" and p.right_clause_id}

    # 只处理弱编号的 missing
    weak_missing = {}
    for pid, p in missing_pairs.items():
        lc = left_map.get(p.left_clause_id)
        if lc and _is_weak_no(lc.clause_no or ""):
            weak_missing[pid] = p

    if not weak_missing:
        return pairs, {"matched_count": 0, "examples": []}

    # 建立 extra 右侧条款的父路径索引
    # parent_path_key -> [right_clause_id]
    extra_by_parent: dict[str, list[str]] = {}
    for p in extra_pairs.values():
        rc = right_map.get(p.right_clause_id)
        if not rc:
            continue
        ppath = tuple(_parent_path(rc))
        extra_by_parent.setdefault(ppath, []).append(p.right_clause_id)

    stats = {"matched_count": 0, "examples": []}
    pair_map = {p.pair_id: p for p in pairs}
    absorbed_right_ids: set[str] = set()

    for pid, mp in weak_missing.items():
        lc = left_map.get(mp.left_clause_id)
        if not lc:
            continue

        l_ppath = tuple(_parent_path(lc))
        candidates_ids = extra_by_parent.get(l_ppath, [])
        if not candidates_ids:
            continue

        # 在同父路径的 extra 候选里找最高分
        # parent_path 完全相同时直接用 text_similarity，不走通用评分
        # 通用评分对弱编号不友好（title_score=0 + OCR置信度权重会把分数压到阈值以下）
        best_rc = None
        best_score = 0.0
        for rc_id in candidates_ids:
            if rc_id in absorbed_right_ids:
                continue
            rc = right_map.get(rc_id)
            if not rc:
                continue
            score = similarity(lc.text or "", rc.text or "")
            if score > best_score:
                best_score = score
                best_rc = rc

        if best_rc is None or best_score < match_threshold:
            continue

        # 找到了同父路径下的匹配，更新 pair
        absorbed_right_ids.add(best_rc.clause_id)

        # 更新 missing pair -> 正常匹配
        pair_map[pid] = MatchedPair(
            pair_id=pid,
            left_clause_id=lc.clause_id,
            right_clause_id=best_rc.clause_id,
            match_type="weak_local_match",
            match_score=round(best_score, 4),
            match_confidence=_score_to_confidence(best_score),
            need_human_review=best_score < 0.85,
        )

        # 找到对应的 extra pair，标记为已吸收（后面会从 pairs 里移除）
        for ep in extra_pairs.values():
            if ep.right_clause_id == best_rc.clause_id:
                pair_map[ep.pair_id] = MatchedPair(
                    pair_id=ep.pair_id,
                    left_clause_id=None,
                    right_clause_id=best_rc.clause_id,
                    match_type="__absorbed__",
                    match_score=0.0,
                    match_confidence=0.0,
                    need_human_review=False,
                )
                break

        stats["matched_count"] += 1
        if len(stats["examples"]) < 10:
            stats["examples"].append({
                "left_clause_id": lc.clause_id,
                "right_clause_id": best_rc.clause_id,
                "left_clause_no": lc.clause_no,
                "right_clause_no": best_rc.clause_no,
                "left_parent_path": list(l_ppath),
                "score": round(best_score, 4),
                "left_text_preview": (lc.text or "")[:60],
                "right_text_preview": (best_rc.text or "")[:60],
            })

    # 重建 pairs，移除被吸收的 extra
    new_pairs = [
        pair_map.get(p.pair_id, p)
        for p in pairs
        if pair_map.get(p.pair_id, p).match_type != "__absorbed__"
    ]

    if stats["matched_count"]:
        logger.info(f"弱编号局部匹配: {stats['matched_count']} 对")

    return new_pairs, stats


def _repair_covered_by_parent(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """
    保守修复：missing/extra 子条款已被对方已匹配父块覆盖。

    这不是重新全局匹配，只处理当前已经未匹配的项，且候选仅来自对方已经
    匹配成功的条款，避免把弱编号重新放回全局竞争。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}

    matched_pairs = [
        p for p in pairs
        if p.match_type not in ("missing_in_right", "extra_in_right")
        and p.left_clause_id and p.right_clause_id
    ]
    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    extra_pairs = [
        p for p in pairs
        if p.match_type == "extra_in_right" and p.right_clause_id
    ]

    stats = {"covered_count": 0, "missing_covered": 0, "extra_covered": 0, "examples": []}

    def _record(direction: str, child: ClauseBlock, parent: ClauseBlock, pair: MatchedPair, score: float, reason: str) -> None:
        stats["covered_count"] += 1
        if direction == "missing_left_covered_by_right_parent":
            stats["missing_covered"] += 1
        else:
            stats["extra_covered"] += 1
        if len(stats["examples"]) < 20:
            stats["examples"].append({
                "direction": direction,
                "pair_id": pair.pair_id,
                "child_clause_id": child.clause_id,
                "child_clause_no": child.clause_no,
                "child_page": child.page_start,
                "parent_clause_id": parent.clause_id,
                "parent_clause_no": parent.clause_no,
                "parent_page": parent.page_start,
                "score": round(score, 4),
                "reason": reason,
                "child_text_preview": (child.text or "")[:80],
                "parent_text_preview": (parent.text or "")[:80],
            })

    # missing 左侧子条款被右侧已匹配父块覆盖
    for mp in missing_pairs:
        child = left_map.get(mp.left_clause_id or "")
        if not child:
            continue
        best_parent = None
        best_score = 0.0
        best_reason = ""
        for matched in matched_pairs:
            parent = right_map.get(matched.right_clause_id or "")
            sibling = left_map.get(matched.left_clause_id or "")
            if not parent or not sibling:
                continue
            ok, score, reason = _is_covered_by_parent_like(child, parent, sibling)
            if ok and score > best_score:
                best_parent = parent
                best_score = score
                best_reason = reason

        if best_parent:
            pair_map[mp.pair_id] = MatchedPair(
                pair_id=mp.pair_id,
                left_clause_id=child.clause_id,
                right_clause_id=best_parent.clause_id,
                match_type="covered_by_parent",
                match_score=round(best_score, 4),
                match_confidence=min(0.85, _score_to_confidence(best_score)),
                need_human_review=True,
            )
            _record("missing_left_covered_by_right_parent", child, best_parent, mp, best_score, best_reason)

    # extra 右侧子条款被左侧已匹配父块覆盖
    for ep in extra_pairs:
        child = right_map.get(ep.right_clause_id or "")
        if not child:
            continue
        best_parent = None
        best_score = 0.0
        best_reason = ""
        for matched in matched_pairs:
            parent = left_map.get(matched.left_clause_id or "")
            sibling = right_map.get(matched.right_clause_id or "")
            if not parent or not sibling:
                continue
            ok, score, reason = _is_covered_by_parent_like(child, parent, sibling)
            if ok and score > best_score:
                best_parent = parent
                best_score = score
                best_reason = reason

        if best_parent:
            pair_map[ep.pair_id] = MatchedPair(
                pair_id=ep.pair_id,
                left_clause_id=best_parent.clause_id,
                right_clause_id=child.clause_id,
                match_type="covered_by_parent",
                match_score=round(best_score, 4),
                match_confidence=min(0.85, _score_to_confidence(best_score)),
                need_human_review=True,
            )
            _record("extra_right_covered_by_left_parent", child, best_parent, ep, best_score, best_reason)

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(
            f"父块覆盖修复: {stats['covered_count']} 条 "
            f"(missing={stats['missing_covered']} extra={stats['extra_covered']})"
        )
    return new_pairs, stats


def _is_covered_by_parent_like(
    child: ClauseBlock,
    parent: ClauseBlock,
    sibling: ClauseBlock,
) -> tuple[bool, float, str]:
    """判断 child 是否疑似已包含在对方 parent 大块中。"""
    if not _safe_same_region(child, parent):
        return False, 0.0, "different_region"
    if not _safe_same_region(child, sibling):
        return False, 0.0, "different_sibling_region"
    if not _page_near_ranges(child, parent, threshold=2):
        return False, 0.0, "far_page"

    c_role = getattr(child, "block_role", None) or "unknown"
    p_role = getattr(parent, "block_role", None) or "unknown"
    if {c_role, p_role} == {"appendix_toc", "appendix_body"}:
        return False, 0.0, "toc_body_mismatch"

    c_no = _canonical_clause_no(child.clause_no or "")
    p_no = _canonical_clause_no(parent.clause_no or "")
    s_no = _canonical_clause_no(sibling.clause_no or "")

    relation_score, relation_reason = _parent_relation_score(c_no, p_no, s_no, child, parent)
    if relation_score <= 0:
        return False, 0.0, "no_parent_relation"

    coverage_score, coverage_reason = _text_coverage_score(child, parent)
    if coverage_score <= 0:
        return False, 0.0, "no_text_coverage"

    final_score = min(0.95, max(relation_score, coverage_score) * 0.45 + coverage_score * 0.55)
    min_required = 0.72 if len(normalize_for_compare(child.text or "")) < 60 else 0.78
    if final_score < min_required:
        return False, final_score, "below_threshold"
    return True, final_score, f"{relation_reason}+{coverage_reason}"


def _safe_same_region(a: ClauseBlock, b: ClauseBlock) -> bool:
    ar = _region_key(a)
    br = _region_key(b)
    return not ar or not br or ar == br


def _region_key(clause: ClauseBlock) -> str:
    path = _effective_path(getattr(clause, "clause_path", []) or [])
    if not path:
        role = getattr(clause, "block_role", None) or ""
        return "appendix" if role.startswith("appendix") else ""
    for item in path:
        if str(item).startswith("附件"):
            return str(item)
    if path and str(path[0]) in ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一"):
        return str(path[0])
    return str(path[0])


def _page_near_ranges(a: ClauseBlock, b: ClauseBlock, threshold: int = 2) -> bool:
    a_start, a_end = a.page_start or 0, a.page_end or a.page_start or 0
    b_start, b_end = b.page_start or 0, b.page_end or b.page_start or 0
    if not a_start or not b_start:
        return False
    if a_start <= b_end and b_start <= a_end:
        return True
    return min(abs(a_start - b_end), abs(b_start - a_end)) <= threshold


def _parent_relation_score(
    child_no: str,
    parent_no: str,
    sibling_no: str,
    child: ClauseBlock,
    parent: ClauseBlock,
) -> tuple[float, str]:
    if not child_no:
        return 0.0, "no_child_no"

    inferred_parent = _canonical_clause_no(get_parent_clause_no(child_no) or "")
    declared_parent = _canonical_clause_no(getattr(child, "parent_no", None) or "")

    if parent_no and parent_no in {inferred_parent, declared_parent}:
        return 0.95, "direct_parent_no"

    if sibling_no and sibling_no in {inferred_parent, declared_parent}:
        return 0.88, "matched_sibling_is_parent"

    if parent_no and child_no.startswith(parent_no + "."):
        return 0.90, "decimal_child_of_parent"

    parent_text = normalize_for_compare(parent.text or "")
    if child_no and child_no in parent_text:
        return 0.78, "child_no_in_parent_text"

    # 11 / 12 / 13 这类父标题可被 11.1 / 12.1 / 13.1 所在大块覆盖。
    if re.match(r"^\d{1,2}$", child_no) and (
        parent_no.startswith(child_no + ".") or sibling_no.startswith(child_no + ".")
    ):
        return 0.76, "integer_parent_title_covered_by_child_block"

    return 0.0, "no_relation"


def _text_coverage_score(child: ClauseBlock, parent: ClauseBlock) -> tuple[float, str]:
    child_text = normalize_for_compare(child.text or "")
    parent_text = normalize_for_compare(parent.text or "")
    child_title = normalize_for_compare(child.title or "")
    if not child_text or not parent_text:
        return 0.0, "empty_text"

    if len(child_text) <= 40:
        probe = child_title or child_text
        if probe and probe in parent_text:
            return 0.92, "short_title_contained"
        if child_text in parent_text:
            return 0.90, "short_text_contained"

    probe = _core_probe(child_text)
    if probe and probe in parent_text:
        return 0.88, "core_probe_contained"

    sim = similarity(child_text[:500], parent_text[:800])
    if sim >= 0.80:
        return sim, "text_similarity"

    # OCR 截断常见：一侧是另一侧开头的可见前缀。
    prefix = child_text[:80]
    if len(prefix) >= 40 and prefix in parent_text:
        return 0.82, "visible_prefix_contained"

    return 0.0, "not_covered"


def _core_probe(text: str) -> str:
    """取一段较稳定的核心文本用于包含判断。"""
    if not text:
        return ""
    # 去掉开头条款编号，避免只靠编号命中。
    cleaned = re.sub(r"^(?:第[一二三四五六七八九十百]+条|附件[一二三四五六七八九十\d-]+|[（(]?\d{1,2}[）)]?|[一二三四五六七八九十]+)[.、:：]?", "", text)
    if len(cleaned) < 20:
        return cleaned
    return cleaned[:120]

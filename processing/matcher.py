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
    is_weak_clause_no, get_parent_clause_no,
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


def _has_same_parent_context(lc: ClauseBlock, rc: ClauseBlock) -> bool:
    """弱编号/局部重复编号高置信匹配必须依赖非空且一致的父路径。"""
    l_ctx = tuple(_parent_path(lc))
    r_ctx = tuple(_parent_path(rc))
    return bool(l_ctx and r_ctx and l_ctx == r_ctx)


def _is_local_repeated_no(clause_no: str) -> bool:
    """matcher 统一使用 text_utils.is_weak_clause_no 的弱编号口径。"""
    no = _canonical_clause_no(clause_no)
    return bool(no) and is_weak_clause_no(no)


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


def _clause_identity_key(clause: ClauseBlock) -> tuple:
    """Clause id can repeat for OCR fallback blocks, so include page and source block identity."""
    return (
        clause.clause_id,
        clause.source_file,
        clause.page_start,
        clause.page_end,
        tuple(clause.source_blocks or []),
        _text_fingerprint(clause.text or ""),
    )


def _text_fingerprint(text: str, limit: int = 120) -> str:
    return normalize_for_compare(text or "")[:limit]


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
    no_is_local_repeated = _is_local_repeated_no(l_no) or _is_local_repeated_no(r_no)
    same_parent_context = _has_same_parent_context(lc, rc)

    if (
        same_no
        and _is_near_page(lc, rc)
        and text_score >= _HIGH_TEXT_SIMILARITY
        and not role_reason
        and (not no_is_local_repeated or same_parent_context)
    ):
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
        or (same_no and not no_is_local_repeated)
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
        if not no_is_local_repeated:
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

    either_weak = no_is_local_repeated

    if either_weak:
        ctx_score = _context_score(lc, rc)

        if same_parent_context and ctx_score >= 0.8:
            ctx_adjustment = +0.05
            ctx_reason = "weak_context_boosted"
            if context_stats is not None:
                context_stats["candidate_boosted"] = context_stats.get("candidate_boosted", 0) + 1
        elif same_parent_context or ctx_score >= 0.5:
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
    matched_right_keys: set[tuple] = set()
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

    def _right_key(clause: ClauseBlock) -> tuple:
        return _clause_identity_key(clause)

    # 第一轮：为每个左侧条款找最佳右侧匹配
    for lc in left_clauses:
        best_rc: ClauseBlock | None = None
        best_score = 0.0
        best_type = "text"
        best_breakdown: dict = {}

        for rc in right_clauses:
            if _right_key(rc) in matched_right_keys:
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
                if _is_local_repeated_no(lc_no) or _is_local_repeated_no(rc_no):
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
            matched_right_keys.add(_right_key(best_rc))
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
                if _is_local_repeated_no(lc_no) and best_breakdown.get("context_reason") == "weak_context_downgraded":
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
        if _right_key(rc) not in matched_right_keys:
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

    # 第四点五轮：附件内局部编号精确修复
    pairs, appendix_local_stats = _match_appendix_locally(
        pairs, left_clauses, right_clauses, match_threshold,
    )

    # 第五轮：已匹配父块覆盖 missing/extra 子条款
    pairs, covered_stats = _repair_covered_by_parent(
        pairs, left_clauses, right_clauses,
    )

    # 第六轮：同页同编号正文短块优先配对
    pairs, local_same_no_stats = _repair_local_same_no_unmatched(
        pairs, left_clauses, right_clauses,
    )

    # 第七轮：落单短块/续段被对侧已匹配长块覆盖
    pairs, contained_stats = _repair_unmatched_contained_by_matched(
        pairs, left_clauses, right_clauses,
    )

    # 第八轮：任一侧落单子条款被对侧相邻父块/大块覆盖
    pairs, child_parent_stats = _repair_left_child_covered_by_right_block(
        pairs, left_clauses, right_clauses,
    )

    # 第九轮：结构标题孤立块被后续子条款覆盖
    pairs, structure_title_stats = _repair_structure_titles(
        pairs, left_clauses, right_clauses,
    )

    # 第十轮：剩余 missing/extra 镜像配对修复
    pairs, mirror_stats = _repair_unmatched_mirrors(
        pairs, left_clauses, right_clauses,
    )

    # 第十一轮：无编号 OCR 重复块去重/归并
    pairs, duplicate_unmatched_stats = _repair_duplicate_unmatched_blocks(
        pairs, left_clauses, right_clauses,
    )

    # 第十二轮：同侧已有匹配块覆盖剩余重复附件标题/分页残留
    pairs, matched_duplicate_stats = _repair_duplicate_unmatched_against_matched(
        pairs, left_clauses, right_clauses,
    )

    # 第十三轮：附件 OCR 不完整导致的一缺一增合并为解析异常对
    pairs, attachment_issue_stats = _repair_attachment_parse_issue_pairs(
        pairs, left_clauses, right_clauses,
    )

    # 把上下文诊断合并进 resolution_examples（供 match_diagnostics 使用）
    combined_diag = resolution_examples + [
        {"__context_stats__": context_stats},
        {"__merge_stats__": merge_stats},
        {"__weak_local_stats__": weak_local_stats},
        {"__appendix_local_stats__": appendix_local_stats},
        {"__covered_by_parent_stats__": covered_stats},
        {"__local_same_no_stats__": local_same_no_stats},
        {"__contained_by_matched_stats__": contained_stats},
        {"__child_parent_cover_stats__": child_parent_stats},
        {"__structure_title_stats__": structure_title_stats},
        {"__mirror_repair_stats__": mirror_stats},
        {"__duplicate_unmatched_stats__": duplicate_unmatched_stats},
        {"__matched_duplicate_stats__": matched_duplicate_stats},
        {"__attachment_issue_stats__": attachment_issue_stats},
    ]

    logger.info(
        f"块级匹配完成: {len(pairs)} 对，"
        f"匹配={sum(1 for p in pairs if p.match_type not in ('missing_in_right','extra_in_right'))}，"
        f"缺失={sum(1 for p in pairs if p.match_type=='missing_in_right')}，"
        f"新增={sum(1 for p in pairs if p.match_type=='extra_in_right')}，"
        f"父子归并={merge_stats.get('merged_count', 0)}，"
        f"弱编号局部匹配={weak_local_stats.get('matched_count', 0)}，"
        f"附件局部匹配={appendix_local_stats.get('matched_count', 0)}，"
        f"父块覆盖={covered_stats.get('covered_count', 0)}，"
        f"同页编号修复={local_same_no_stats.get('repaired_count', 0)}，"
        f"长块覆盖={contained_stats.get('covered_count', 0)}，"
        f"子条款覆盖={child_parent_stats.get('covered_count', 0)}，"
        f"结构标题归并={structure_title_stats.get('covered_count', 0)}，"
        f"镜像配对={mirror_stats.get('repaired_count', 0)}，"
        f"重复块归并={duplicate_unmatched_stats.get('deduped_count', 0)}，"
        f"已匹配重复块归并={matched_duplicate_stats.get('deduped_count', 0)}，"
        f"附件异常归并={attachment_issue_stats.get('paired_count', 0)}"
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
    claimed_left_by_pair: dict[str, str] = {}
    stable_left_ids = _stable_duplicate_left_ids(pairs, left_map, right_map)
    reserved_left_ids = _reserved_left_ids_for_near_right(left_clauses, right_clauses, pairs)
    moved_left_ids: dict[str, dict] = {}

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
            same_parent_bonus = 0.18 if _has_same_parent_context(cand, rc) else 0.0
            same_region_bonus = 0.08 if _safe_same_region(cand, rc) else -0.12
            exact_page_bonus = 0.12 if (cand.page_start or 0) == (rc.page_start or 0) else 0.0
            distance_penalty = min(0.20, abs((cand.page_start or 0) - (rc.page_start or 0)) * 0.02)
            combined = min(
                1.0,
                base_score + page_bonus + same_parent_bonus + same_region_bonus + exact_page_bonus - distance_penalty,
            )
            breakdown["page_bonus"] = round(page_bonus, 4)
            breakdown["same_parent_bonus"] = round(same_parent_bonus, 4)
            breakdown["same_region_bonus"] = round(same_region_bonus, 4)
            breakdown["exact_page_bonus"] = round(exact_page_bonus, 4)
            breakdown["distance_penalty"] = round(distance_penalty, 4)
            breakdown["combined_with_page"] = round(combined, 4)
            scored.append((combined, cand, breakdown))

        scored.sort(key=lambda x: -x[0])
        best_score, best_cand, best_breakdown = scored[0]

        if best_cand.clause_id != lc.clause_id and best_score > 0:
            if best_cand.clause_id in stable_left_ids:
                continue
            if lc.clause_id in reserved_left_ids and best_cand.clause_id != lc.clause_id:
                continue

            current_score, _, current_breakdown = _score_pair_detailed(lc, rc)
            current_breakdown["page_bonus"] = round(_page_proximity_score(lc, rc) * 0.15, 4)
            current_breakdown["same_parent_bonus"] = round(0.18 if _has_same_parent_context(lc, rc) else 0.0, 4)
            current_breakdown["same_region_bonus"] = round(0.08 if _safe_same_region(lc, rc) else -0.12, 4)
            current_breakdown["exact_page_bonus"] = round(0.12 if (lc.page_start or 0) == (rc.page_start or 0) else 0.0, 4)
            current_breakdown["distance_penalty"] = round(
                min(0.20, abs((lc.page_start or 0) - (rc.page_start or 0)) * 0.02), 4
            )
            current_combined = (
                current_score
                + current_breakdown["page_bonus"]
                + current_breakdown["same_parent_bonus"]
                + current_breakdown["same_region_bonus"]
                + current_breakdown["exact_page_bonus"]
                - current_breakdown["distance_penalty"]
            )
            current_breakdown["combined_with_page"] = round(current_combined, 4)

            if _should_keep_current_duplicate_candidate(lc, rc, best_cand, current_combined, best_score):
                continue

            if best_score - current_combined > 0.05:
                occupying_pair = None
                for other in pairs:
                    if (
                        other.pair_id != pair.pair_id
                        and other.left_clause_id == best_cand.clause_id
                        and other.match_type not in ("extra_in_right", "missing_in_right")
                    ):
                        occupying_pair = other
                        break
                if occupying_pair:
                    logger.info(
                        f"重复候选重解析跳过: {l_no} | "
                        f"候选 {best_cand.clause_id}(p{best_cand.page_start}) "
                        f"已被 {occupying_pair.pair_id} 占用"
                    )
                    continue
                if best_cand.clause_id in claimed_left_by_pair:
                    continue
                claimed_left_by_pair[best_cand.clause_id] = pair.pair_id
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
                moved_left_ids[lc.clause_id] = {
                    "replaced_in_pair": pair.pair_id,
                    "target_right_clause_id": pair.right_clause_id,
                    "reason": "duplicate_candidate_reassigned",
                }

    updated_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    existing_missing_left_ids = {
        p.left_clause_id for p in updated_pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    }
    max_pair_no = _max_pair_number(updated_pairs)
    for left_id, info in moved_left_ids.items():
        if left_id in existing_missing_left_ids:
            continue
        max_pair_no += 1
        updated_pairs.append(MatchedPair(
            pair_id=f"pair_{max_pair_no:03d}",
            left_clause_id=left_id,
            right_clause_id=None,
            match_type="missing_in_right",
            match_score=0.0,
            match_confidence=0.0,
            need_human_review=True,
        ))
        resolution_examples.append({
            "released_left_clause_id": left_id,
            "released_left_clause_no": getattr(left_map.get(left_id), "clause_no", None),
            "released_left_page": getattr(left_map.get(left_id), "page_start", None),
            **info,
        })
    return updated_pairs, resolution_examples


def _max_pair_number(pairs: list[MatchedPair]) -> int:
    max_no = 0
    for pair in pairs:
        m = re.search(r"(\d+)$", pair.pair_id or "")
        if m:
            max_no = max(max_no, int(m.group(1)))
    return max_no


def _stable_duplicate_left_ids(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
) -> set[str]:
    """左侧条款已经与同页/近页同编号右侧条款稳定配对时，禁止被其他右侧重复编号抢走。"""
    stable: set[str] = set()
    for pair in pairs:
        if pair.match_type in ("missing_in_right", "extra_in_right"):
            continue
        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        if not lc or not rc:
            continue
        if not _same_clause_no(lc.clause_no or "", rc.clause_no or ""):
            continue
        if not _page_near_ranges(lc, rc, threshold=1):
            continue
        if _safe_same_region(lc, rc) or _has_same_parent_context(lc, rc):
            stable.add(lc.clause_id)
            continue
        text_score = similarity((lc.text or "")[:500], (rc.text or "")[:500])
        coverage, _ = _mutual_visible_coverage_score(lc, rc)
        if max(text_score, coverage) >= 0.62:
            stable.add(lc.clause_id)
    return stable


def _reserved_left_ids_for_near_right(
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    pairs: list[MatchedPair],
) -> set[str]:
    """
    若左侧重复编号条款与某个同页/近页右侧同编号条款明显对应，则该左侧条款保留给
    近页目标，不能被远页重复编号重解析抢走。
    """
    matched_right_ids = {
        p.right_clause_id for p in pairs
        if p.right_clause_id and p.match_type not in ("missing_in_right", "extra_in_right")
    }
    reserved: set[str] = set()
    for lc in left_clauses:
        l_no = _canonical_clause_no(lc.clause_no or "")
        if not l_no:
            continue
        for rc in right_clauses:
            if rc.clause_id in matched_right_ids:
                continue
            if not _same_clause_no(l_no, rc.clause_no or ""):
                continue
            if not _page_near_ranges(lc, rc, threshold=1):
                continue
            if not _safe_same_region(lc, rc) and not _has_same_parent_context(lc, rc):
                continue
            text_score = similarity((lc.text or "")[:500], (rc.text or "")[:500])
            coverage, _ = _mutual_visible_coverage_score(lc, rc)
            if max(text_score, coverage) >= 0.55:
                reserved.add(lc.clause_id)
                break
    return reserved


def _should_keep_current_duplicate_candidate(
    current: ClauseBlock,
    target: ClauseBlock,
    challenger: ClauseBlock,
    current_score: float,
    challenger_score: float,
) -> bool:
    """
    重复编号重解析的硬保护。

    若当前候选与目标同页/近页、同编号且上下文一致，跨页候选不能只凭轻微分数优势
    抢走它。典型问题是同一个 34.1 在多页出现，p21 的右侧 34.1 不应被 p28 的
    左侧 34.1 替换。
    """
    if not _same_clause_no(current.clause_no or "", target.clause_no or ""):
        return False

    current_page_gap = abs((current.page_start or 0) - (target.page_start or 0))
    challenger_page_gap = abs((challenger.page_start or 0) - (target.page_start or 0))
    if current_page_gap > 1:
        return False
    if challenger_page_gap <= current_page_gap:
        return False

    if not (_safe_same_region(current, target) or _has_same_parent_context(current, target)):
        return False

    current_text = normalize_for_compare(current.text or "")
    target_text = normalize_for_compare(target.text or "")
    text_score = similarity(current_text[:500], target_text[:500])
    coverage, _ = _mutual_visible_coverage_score(current, target)

    if max(text_score, coverage) >= 0.58:
        return challenger_score - current_score <= 0.18
    return challenger_score - current_score <= 0.08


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
        if lc and _is_local_repeated_no(lc.clause_no or ""):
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
        if not l_ppath:
            continue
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


def _match_appendix_locally(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    match_threshold: float,
) -> tuple[list[MatchedPair], dict]:
    """
    附件内局部编号修复。

    附件正文里 1/2/3/4 这类编号高度重复，但同一附件、同页/邻页、文本高度
    相似时应优先恢复精确配对。允许从 covered_by_parent 中释放被错误占用的右侧
    条款，解决附件父块误吸收子条款的问题。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}

    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    used_right = {
        p.right_clause_id: p
        for p in pairs
        if p.right_clause_id and p.match_type not in ("extra_in_right", "missing_in_right")
    }
    extra_pairs = {
        p.right_clause_id: p
        for p in pairs
        if p.right_clause_id and p.match_type == "extra_in_right"
    }

    stats = {"matched_count": 0, "examples": []}
    absorbed_pair_ids: set[str] = set()

    for mp in missing_pairs:
        lc = left_map.get(mp.left_clause_id or "")
        if not lc or not _is_appendix_local_clause(lc):
            continue

        best_rc = None
        best_pair = None
        best_score = 0.0
        for rc in right_clauses:
            if not _is_appendix_local_clause(rc):
                continue
            ok, score, reason = _is_appendix_local_match(lc, rc)
            if not ok or score <= best_score:
                continue
            occupying = used_right.get(rc.clause_id)
            if occupying and occupying.match_type not in ("covered_by_parent", "repaired_unmatched_pair"):
                continue
            best_rc = rc
            best_pair = occupying or extra_pairs.get(rc.clause_id)
            best_score = score

        if not best_rc or best_score < match_threshold:
            continue

        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=lc.clause_id,
            right_clause_id=best_rc.clause_id,
            match_type="appendix_local_match",
            match_score=round(best_score, 4),
            match_confidence=_score_to_confidence(best_score),
            need_human_review=best_score < 0.90,
        )

        if best_pair and best_pair.pair_id != mp.pair_id:
            pair_map[best_pair.pair_id] = MatchedPair(
                pair_id=best_pair.pair_id,
                left_clause_id=best_pair.left_clause_id,
                right_clause_id=best_pair.right_clause_id,
                match_type="__absorbed__",
                match_score=0.0,
                match_confidence=0.0,
                need_human_review=False,
            )
            absorbed_pair_ids.add(best_pair.pair_id)

        stats["matched_count"] += 1
        if len(stats["examples"]) < 20:
            stats["examples"].append({
                "left_clause_id": lc.clause_id,
                "right_clause_id": best_rc.clause_id,
                "left_clause_no": lc.clause_no,
                "right_clause_no": best_rc.clause_no,
                "left_page": lc.page_start,
                "right_page": best_rc.page_start,
                "score": round(best_score, 4),
                "left_text_preview": (lc.text or "")[:80],
                "right_text_preview": (best_rc.text or "")[:80],
            })

    new_pairs = [
        pair_map.get(p.pair_id, p)
        for p in pairs
        if pair_map.get(p.pair_id, p).match_type != "__absorbed__"
    ]
    if stats["matched_count"]:
        logger.info(f"附件内局部匹配: {stats['matched_count']} 对")
    return new_pairs, stats


def _is_appendix_local_clause(clause: ClauseBlock) -> bool:
    role = getattr(clause, "block_role", None) or ""
    path = _effective_path(getattr(clause, "clause_path", []) or [])
    in_appendix = any(str(item).startswith("附件") for item in path)
    return in_appendix or role in ("appendix_body", "table")


def _is_appendix_local_match(lc: ClauseBlock, rc: ClauseBlock) -> tuple[bool, float, str]:
    if not _page_near_ranges(lc, rc, threshold=1):
        return False, 0.0, "far_page"
    if not _same_clause_no(lc.clause_no or "", rc.clause_no or ""):
        return False, 0.0, "different_no"
    if not _safe_same_region(lc, rc):
        return False, 0.0, "different_region"
    text_score = similarity(lc.text or "", rc.text or "")
    coverage, coverage_reason = _mutual_visible_coverage_score(lc, rc)
    score = max(text_score, coverage)
    if score >= 0.82:
        return True, min(0.95, score), coverage_reason
    return False, score, "low_similarity"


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


def _repair_unmatched_mirrors(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """
    保守修复剩余 missing/extra 镜像项。

    只在“同编号/近页/同区域/文本高度相似或可见文本覆盖”同时成立时，把一对
    missing_in_right + extra_in_right 合并为 repaired_unmatched_pair。它不会参与
    全局竞争，只处理已经落单的项，避免重新制造弱编号错配。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}

    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    extra_pairs = [
        p for p in pairs
        if p.match_type == "extra_in_right" and p.right_clause_id
    ]

    stats = {"repaired_count": 0, "examples": []}
    absorbed_extra_pair_ids: set[str] = set()
    absorbed_right_ids: set[str] = set()

    for mp in missing_pairs:
        lc = left_map.get(mp.left_clause_id or "")
        if not lc or _is_non_body_signature_block(lc):
            continue

        best_ep: MatchedPair | None = None
        best_rc: ClauseBlock | None = None
        best_score = 0.0
        best_reason = ""

        for ep in extra_pairs:
            if ep.pair_id in absorbed_extra_pair_ids or ep.right_clause_id in absorbed_right_ids:
                continue
            rc = right_map.get(ep.right_clause_id or "")
            if not rc or _is_non_body_signature_block(rc):
                continue

            ok, score, reason = _is_repairable_unmatched_pair(lc, rc)
            if ok and score > best_score:
                best_ep = ep
                best_rc = rc
                best_score = score
                best_reason = reason

        if not best_ep or not best_rc:
            continue

        absorbed_extra_pair_ids.add(best_ep.pair_id)
        absorbed_right_ids.add(best_rc.clause_id)
        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=lc.clause_id,
            right_clause_id=best_rc.clause_id,
            match_type="repaired_unmatched_pair",
            match_score=round(best_score, 4),
            match_confidence=min(0.85, _score_to_confidence(best_score)),
            need_human_review=True,
        )
        pair_map[best_ep.pair_id] = MatchedPair(
            pair_id=best_ep.pair_id,
            left_clause_id=None,
            right_clause_id=best_rc.clause_id,
            match_type="__absorbed__",
            match_score=0.0,
            match_confidence=0.0,
            need_human_review=False,
        )

        stats["repaired_count"] += 1
        if len(stats["examples"]) < 20:
            stats["examples"].append({
                "missing_pair_id": mp.pair_id,
                "extra_pair_id": best_ep.pair_id,
                "left_clause_id": lc.clause_id,
                "right_clause_id": best_rc.clause_id,
                "left_clause_no": lc.clause_no,
                "right_clause_no": best_rc.clause_no,
                "left_page": lc.page_start,
                "right_page": best_rc.page_start,
                "score": round(best_score, 4),
                "reason": best_reason,
                "left_text_preview": (lc.text or "")[:80],
                "right_text_preview": (best_rc.text or "")[:80],
            })

    new_pairs = [
        pair_map.get(p.pair_id, p)
        for p in pairs
        if pair_map.get(p.pair_id, p).match_type != "__absorbed__"
    ]

    if stats["repaired_count"]:
        logger.info(f"镜像缺失/新增配对修复: {stats['repaired_count']} 对")
    return new_pairs, stats


def _repair_left_child_covered_by_right_block(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """任一侧落单子条款内容被对侧相邻父块/大块覆盖时，归并为 covered_by_parent。

    这里必须是方向无关的：如果用户把两个 PDF 输入顺序对调，同样应该能把
    ``missing_in_right`` 或 ``extra_in_right`` 中的落单块，在对侧附近大块里找
    到可见文本覆盖证据。不能把扫描件、最终版、右侧写死。
    """
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    extra_pairs = [
        p for p in pairs
        if p.match_type == "extra_in_right" and p.right_clause_id
    ]
    stats = {
        "covered_count": 0,
        "missing_covered": 0,
        "extra_covered": 0,
        "examples": [],
    }

    def _record(
        pair: MatchedPair,
        orphan: ClauseBlock,
        opposite: ClauseBlock,
        score: float,
        reason: str,
        direction: str,
    ) -> None:
        stats["covered_count"] += 1
        if direction == "left_orphan_covered_by_right":
            stats["missing_covered"] += 1
        else:
            stats["extra_covered"] += 1
        if len(stats["examples"]) < 20:
            stats["examples"].append({
                "direction": direction,
                "pair_id": pair.pair_id,
                "orphan_clause_id": orphan.clause_id,
                "orphan_clause_no": orphan.clause_no,
                "orphan_side": orphan.source_file,
                "orphan_page": orphan.page_start,
                "opposite_clause_id": opposite.clause_id,
                "opposite_clause_no": opposite.clause_no,
                "opposite_side": opposite.source_file,
                "opposite_page": opposite.page_start,
                "score": round(score, 4),
                "reason": reason,
                "orphan_text_preview": (orphan.text or "")[:100],
                "opposite_text_preview": (opposite.text or "")[:140],
            })

    def _find_best_cover(orphan: ClauseBlock, opposite_clauses: list[ClauseBlock]) -> tuple[ClauseBlock | None, float, str]:
        if _is_local_repeated_no(orphan.clause_no or "") and not _has_explicit_parent_context(orphan):
            return None, 0.0, "weak_no_without_parent_context"
        best_block = None
        best_score = 0.0
        best_reason = ""
        for candidate in opposite_clauses:
            ok, score, reason = _is_orphan_clause_covered_by_opposite_block(orphan, candidate)
            if ok and score > best_score:
                best_block = candidate
                best_score = score
                best_reason = reason
        return best_block, best_score, best_reason

    for mp in missing_pairs:
        orphan = left_map.get(mp.left_clause_id or "")
        if not orphan:
            continue
        best_block, best_score, best_reason = _find_best_cover(orphan, right_clauses)
        if not best_block:
            continue
        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=orphan.clause_id,
            right_clause_id=best_block.clause_id,
            match_type="covered_by_parent",
            match_score=round(best_score, 4),
            match_confidence=min(0.85, _score_to_confidence(best_score)),
            need_human_review=True,
        )
        _record(mp, orphan, best_block, best_score, best_reason, "left_orphan_covered_by_right")

    for ep in extra_pairs:
        orphan = right_map.get(ep.right_clause_id or "")
        if not orphan:
            continue
        best_block, best_score, best_reason = _find_best_cover(orphan, left_clauses)
        if not best_block:
            continue
        pair_map[ep.pair_id] = MatchedPair(
            pair_id=ep.pair_id,
            left_clause_id=best_block.clause_id,
            right_clause_id=orphan.clause_id,
            match_type="covered_by_parent",
            match_score=round(best_score, 4),
            match_confidence=min(0.85, _score_to_confidence(best_score)),
            need_human_review=True,
        )
        _record(ep, orphan, best_block, best_score, best_reason, "right_orphan_covered_by_left")

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(
            "落单条款被对侧邻近大块覆盖修复: "
            f"{stats['covered_count']} 条 "
            f"(missing={stats['missing_covered']} extra={stats['extra_covered']})"
        )
    return new_pairs, stats


def _has_explicit_parent_context(clause: ClauseBlock) -> bool:
    """弱编号只有在已有明确父路径时才允许进入父块覆盖修复。"""
    path = _effective_path(getattr(clause, "clause_path", []) or [])
    no = _canonical_clause_no(clause.clause_no or "")
    parent = _canonical_clause_no(getattr(clause, "parent_no", None) or "")
    if parent:
        return True
    if no and path and _canonical_clause_no(str(path[-1])) == no:
        return len(path) >= 3
    return len(path) >= 2


def _is_orphan_clause_covered_by_opposite_block(orphan: ClauseBlock, opposite_block: ClauseBlock) -> tuple[bool, float, str]:
    if not _page_near_ranges(orphan, opposite_block, threshold=1):
        return False, 0.0, "far_page"
    if _is_non_body_signature_block(opposite_block):
        return False, 0.0, "signature_block"
    if not _safe_same_region(orphan, opposite_block):
        return False, 0.0, "different_region"

    orphan_text = _body_text_for_compare(orphan.text or "")
    opposite_text = _body_text_for_compare(opposite_block.text or "")
    if not orphan_text or not opposite_text:
        return False, 0.0, "empty_text"

    orphan_no = _canonical_clause_no(orphan.clause_no or "")
    opposite_no = _canonical_clause_no(opposite_block.clause_no or "")
    orphan_parent = _canonical_clause_no(getattr(orphan, "parent_no", None) or get_parent_clause_no(orphan_no) or "")
    opposite_parent = _canonical_clause_no(getattr(opposite_block, "parent_no", None) or get_parent_clause_no(opposite_no) or "")

    relation = 0.0
    relation_reason = ""
    if orphan_parent and opposite_no == orphan_parent:
        relation, relation_reason = 0.95, "opposite_is_direct_parent"
    elif orphan_parent and opposite_parent == orphan_parent:
        relation, relation_reason = 0.88, "same_parent"
    elif opposite_no and orphan_no.startswith(opposite_no + "."):
        relation, relation_reason = 0.90, "opposite_decimal_parent"
    elif orphan_no and orphan_no in opposite_text:
        relation, relation_reason = 0.82, "orphan_no_in_opposite_text"
    elif orphan_parent and orphan_parent in opposite_text:
        relation, relation_reason = 0.78, "parent_no_in_opposite_text"
    else:
        for orphan_probe in _core_probe_variants(orphan_text, orphan.title or ""):
            if orphan_probe and len(orphan_probe) >= 16 and orphan_probe in opposite_text:
                relation, relation_reason = 0.80, "orphan_core_text_in_opposite"
                break

    if relation <= 0:
        return False, 0.0, "no_parent_relation"

    coverage, coverage_reason = _text_coverage_score(orphan, opposite_block)
    if coverage <= 0:
        return False, 0.0, coverage_reason
    score = min(0.92, relation * 0.35 + coverage * 0.65)
    if score < 0.72:
        return False, score, "below_threshold"
    return True, score, f"{relation_reason}+{coverage_reason}"


def _repair_structure_titles(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """纯结构标题未被右侧独立切出时，归并到右侧后续子条款。"""
    left_map = {c.clause_id: c for c in left_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    stats = {"covered_count": 0, "examples": []}

    for mp in missing_pairs:
        title = left_map.get(mp.left_clause_id or "")
        if not title or not _is_structure_title_candidate(title):
            continue
        best = _find_right_child_for_structure_title(title, right_clauses)
        if not best:
            continue
        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=title.clause_id,
            right_clause_id=best.clause_id,
            match_type="covered_by_parent",
            match_score=0.82,
            match_confidence=0.85,
            need_human_review=True,
        )
        stats["covered_count"] += 1
        if len(stats["examples"]) < 10:
            stats["examples"].append({
                "pair_id": mp.pair_id,
                "left_clause_id": title.clause_id,
                "left_clause_no": title.clause_no,
                "left_page": title.page_start,
                "right_clause_id": best.clause_id,
                "right_clause_no": best.clause_no,
                "right_page": best.page_start,
                "left_text_preview": (title.text or "")[:80],
                "right_text_preview": (best.text or "")[:120],
            })

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(f"结构标题归并: {stats['covered_count']} 条")
    return new_pairs, stats


def _is_structure_title_candidate(clause: ClauseBlock) -> bool:
    text = _body_text_for_compare(clause.text or "")
    no = _canonical_clause_no(clause.clause_no or "")
    if not text or len(text) > 80:
        return False
    if re.match(r"^第[一二三四五六七八九十百]+部分$", no):
        return True
    if re.match(r"^\d{1,2}$", no) and len(text) <= 40:
        return True
    return False


def _find_right_child_for_structure_title(title: ClauseBlock, right_clauses: list[ClauseBlock]) -> ClauseBlock | None:
    no = _canonical_clause_no(title.clause_no or "")
    title_text = _body_text_for_compare(title.text or "")
    best = None
    best_score = 0.0
    is_top_part = bool(re.match(r"^第[一二三四五六七八九十百]+部分$", no))
    for rc in right_clauses:
        if not _page_near_ranges(title, rc, threshold=2):
            continue
        if _is_non_body_signature_block(rc):
            continue
        r_no = _canonical_clause_no(rc.clause_no or "")
        r_parent = _canonical_clause_no(getattr(rc, "parent_no", None) or get_parent_clause_no(r_no) or "")
        r_text = _body_text_for_compare(rc.text or "")
        score = 0.0
        if no and r_parent == no:
            score = 0.90
        elif no and r_no.startswith(no + "."):
            score = 0.88
        elif title_text and title_text in r_text:
            score = 0.84
        elif no and no in r_text:
            score = 0.78
        elif is_top_part and _is_numbered_body_clause(rc):
            distance = _page_distance(title, rc)
            if distance <= 0:
                score = 0.80
            elif distance == 1:
                score = 0.79
            elif distance == 2:
                score = 0.78
        if score > best_score:
            best = rc
            best_score = score
    return best if best_score >= 0.78 else None


def _is_numbered_body_clause(clause: ClauseBlock) -> bool:
    no = _canonical_clause_no(clause.clause_no or "")
    if not no:
        return False
    role = getattr(clause, "block_role", None) or ""
    if role in ("signature", "appendix_toc"):
        return False
    text = _body_text_for_compare(clause.text or "")
    return len(text) >= 6


def _page_distance(a: ClauseBlock, b: ClauseBlock) -> int:
    a_start, a_end = a.page_start or 0, a.page_end or a.page_start or 0
    b_start, b_end = b.page_start or 0, b.page_end or b.page_start or 0
    if not a_start or not b_start:
        return 999
    if a_start <= b_end and b_start <= a_end:
        return 0
    return min(abs(a_start - b_end), abs(b_start - a_end))


def _repair_local_same_no_unmatched(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """优先修复同页/近页、同编号的正文落单块。"""
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    extra_pairs = [
        p for p in pairs
        if p.match_type == "extra_in_right" and p.right_clause_id
    ]
    absorbed_extra_pair_ids: set[str] = set()
    stats = {"repaired_count": 0, "examples": []}

    for mp in missing_pairs:
        lc = left_map.get(mp.left_clause_id or "")
        if not lc or _is_non_body_signature_block(lc):
            continue
        best_ep = None
        best_rc = None
        best_score = 0.0
        best_reason = ""
        for ep in extra_pairs:
            if ep.pair_id in absorbed_extra_pair_ids:
                continue
            rc = right_map.get(ep.right_clause_id or "")
            if not rc or _is_non_body_signature_block(rc):
                continue
            ok, score, reason = _is_local_same_no_match(lc, rc)
            if ok and score > best_score:
                best_ep = ep
                best_rc = rc
                best_score = score
                best_reason = reason

        if not best_ep or not best_rc:
            continue

        absorbed_extra_pair_ids.add(best_ep.pair_id)
        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=lc.clause_id,
            right_clause_id=best_rc.clause_id,
            match_type="repaired_unmatched_pair",
            match_score=round(best_score, 4),
            match_confidence=min(0.85, _score_to_confidence(best_score)),
            need_human_review=True,
        )
        pair_map[best_ep.pair_id] = MatchedPair(
            pair_id=best_ep.pair_id,
            left_clause_id=None,
            right_clause_id=best_rc.clause_id,
            match_type="__absorbed__",
            match_score=0.0,
            match_confidence=0.0,
            need_human_review=False,
        )

        stats["repaired_count"] += 1
        if len(stats["examples"]) < 10:
            stats["examples"].append({
                "missing_pair_id": mp.pair_id,
                "extra_pair_id": best_ep.pair_id,
                "left_clause_id": lc.clause_id,
                "right_clause_id": best_rc.clause_id,
                "left_clause_no": lc.clause_no,
                "right_clause_no": best_rc.clause_no,
                "left_page": lc.page_start,
                "right_page": best_rc.page_start,
                "score": round(best_score, 4),
                "reason": best_reason,
                "left_text_preview": (lc.text or "")[:100],
                "right_text_preview": (best_rc.text or "")[:100],
            })

    new_pairs = [
        pair_map.get(p.pair_id, p)
        for p in pairs
        if pair_map.get(p.pair_id, p).match_type != "__absorbed__"
    ]
    if stats["repaired_count"]:
        logger.info(f"同页同编号落单修复: {stats['repaired_count']} 对")
    return new_pairs, stats


def _is_local_same_no_match(lc: ClauseBlock, rc: ClauseBlock) -> tuple[bool, float, str]:
    if not _same_clause_no(lc.clause_no or "", rc.clause_no or ""):
        return False, 0.0, "different_no"
    if not _page_near_ranges(lc, rc, threshold=1):
        return False, 0.0, "far_page"
    if not _safe_same_region(lc, rc):
        return False, 0.0, "different_region"

    l_text = _body_text_for_compare(lc.text or "")
    r_text = _body_text_for_compare(rc.text or "")
    if not l_text or not r_text:
        return False, 0.0, "empty_body_text"

    text_sim = similarity(l_text[:500], r_text[:500])
    short, long = (l_text, r_text) if len(l_text) <= len(r_text) else (r_text, l_text)
    contained = len(short) >= 18 and short in long
    probe = _core_probe(short)
    probe_contained = len(probe) >= 16 and probe in long

    if contained:
        return True, 0.90, "same_no_body_contained"
    if probe_contained:
        return True, 0.86, "same_no_core_body_contained"
    if text_sim >= 0.72:
        return True, min(0.86, text_sim), "same_no_body_similarity"
    return False, text_sim, "low_similarity"


def _repair_duplicate_unmatched_blocks(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """同侧同页同文本的无编号 OCR 块只保留一条复核项，其余归并。"""
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    stats = {"deduped_count": 0, "examples": []}
    seen: dict[tuple, MatchedPair] = {}

    for pair in pairs:
        if pair.match_type == "extra_in_right" and pair.right_clause_id:
            side = "right"
            clause = right_map.get(pair.right_clause_id)
        elif pair.match_type == "missing_in_right" and pair.left_clause_id:
            side = "left"
            clause = left_map.get(pair.left_clause_id)
        else:
            continue
        if not clause or (clause.clause_no or "").strip():
            continue
        fp = _text_fingerprint(clause.text or "", limit=200)
        if not fp:
            continue
        key = (side, clause.page_start, fp)
        first = seen.get(key)
        if not first:
            seen[key] = pair
            continue
        if pair.pair_id == first.pair_id:
            continue

        if pair.match_type == "extra_in_right":
            pair_map[pair.pair_id] = MatchedPair(
                pair_id=pair.pair_id,
                left_clause_id=first.left_clause_id,
                right_clause_id=pair.right_clause_id,
                match_type="covered_by_parent",
                match_score=0.90,
                match_confidence=0.85,
                need_human_review=True,
            )
        else:
            pair_map[pair.pair_id] = MatchedPair(
                pair_id=pair.pair_id,
                left_clause_id=pair.left_clause_id,
                right_clause_id=first.right_clause_id,
                match_type="covered_by_parent",
                match_score=0.90,
                match_confidence=0.85,
                need_human_review=True,
            )
        stats["deduped_count"] += 1
        if len(stats["examples"]) < 10:
            stats["examples"].append({
                "pair_id": pair.pair_id,
                "kept_pair_id": first.pair_id,
                "side": side,
                "page": clause.page_start,
                "text_preview": (clause.text or "")[:100],
            })

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["deduped_count"]:
        logger.info(f"重复无编号块归并: {stats['deduped_count']} 条")
    return new_pairs, stats


def _repair_duplicate_unmatched_against_matched(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """剩余落单块若与同侧已匹配块同编号同文本，则视为分页/重复标题残留。"""
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    matched_left: dict[tuple[str, str], ClauseBlock] = {}
    matched_right: dict[tuple[str, str], ClauseBlock] = {}

    for pair in pairs:
        if pair.match_type in ("missing_in_right", "extra_in_right"):
            continue
        if pair.left_clause_id:
            clause = left_map.get(pair.left_clause_id)
            key = _same_side_duplicate_key(clause)
            if key:
                matched_left.setdefault(key, clause)
        if pair.right_clause_id:
            clause = right_map.get(pair.right_clause_id)
            key = _same_side_duplicate_key(clause)
            if key:
                matched_right.setdefault(key, clause)

    stats = {"deduped_count": 0, "missing_deduped": 0, "extra_deduped": 0, "examples": []}

    for pair in pairs:
        if pair.match_type == "extra_in_right" and pair.right_clause_id:
            clause = right_map.get(pair.right_clause_id)
            key = _same_side_duplicate_key(clause)
            parent = matched_right.get(key) if key else None
            if not clause or not parent or parent.clause_id == clause.clause_id:
                continue
            pair_map[pair.pair_id] = MatchedPair(
                pair_id=pair.pair_id,
                left_clause_id=None,
                right_clause_id=clause.clause_id,
                match_type="covered_by_parent",
                match_score=0.90,
                match_confidence=0.85,
                need_human_review=True,
            )
            stats["deduped_count"] += 1
            stats["extra_deduped"] += 1
            _record_matched_duplicate(stats, pair, clause, parent, "extra_duplicate_covered_by_matched")
        elif pair.match_type == "missing_in_right" and pair.left_clause_id:
            clause = left_map.get(pair.left_clause_id)
            key = _same_side_duplicate_key(clause)
            parent = matched_left.get(key) if key else None
            if not clause or not parent or parent.clause_id == clause.clause_id:
                continue
            pair_map[pair.pair_id] = MatchedPair(
                pair_id=pair.pair_id,
                left_clause_id=clause.clause_id,
                right_clause_id=None,
                match_type="covered_by_parent",
                match_score=0.90,
                match_confidence=0.85,
                need_human_review=True,
            )
            stats["deduped_count"] += 1
            stats["missing_deduped"] += 1
            _record_matched_duplicate(stats, pair, clause, parent, "missing_duplicate_covered_by_matched")

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["deduped_count"]:
        logger.info(
            f"已匹配重复块归并: {stats['deduped_count']} 条 "
            f"(missing={stats['missing_deduped']} extra={stats['extra_deduped']})"
        )
    return new_pairs, stats


def _same_side_duplicate_key(clause: ClauseBlock | None) -> tuple[str, str] | None:
    if not clause:
        return None
    no = _canonical_clause_no(clause.clause_no or "")
    if not no:
        return None
    text = _body_text_for_compare(clause.text or "")
    if not text:
        return None
    if len(text) > 80:
        return None
    role = getattr(clause, "block_role", None) or ""
    path = getattr(clause, "clause_path", []) or []
    if not (
        no.startswith("附件")
        or role in ("table", "appendix_body", "appendix_toc")
        or any(str(item).startswith("附件") for item in path)
    ):
        return None
    return no, text


def _record_matched_duplicate(
    stats: dict,
    pair: MatchedPair,
    clause: ClauseBlock,
    parent: ClauseBlock,
    direction: str,
) -> None:
    if len(stats["examples"]) >= 10:
        return
    stats["examples"].append({
        "pair_id": pair.pair_id,
        "direction": direction,
        "clause_id": clause.clause_id,
        "clause_no": clause.clause_no,
        "page": clause.page_start,
        "matched_clause_id": parent.clause_id,
        "matched_page": parent.page_start,
        "text_preview": (clause.text or "")[:100],
    })


def _repair_attachment_parse_issue_pairs(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """附件同名一缺一增但一侧只有标题/盖章时，合并为解析异常对。"""
    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    pair_map = {p.pair_id: p for p in pairs}
    missing_pairs = [
        p for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    ]
    extra_pairs = [
        p for p in pairs
        if p.match_type == "extra_in_right" and p.right_clause_id
    ]
    absorbed_extra_pair_ids: set[str] = set()
    stats = {"paired_count": 0, "examples": []}

    for mp in missing_pairs:
        lc = left_map.get(mp.left_clause_id or "")
        if not _is_attachment_body_like(lc):
            continue
        best_ep = None
        best_rc = None
        best_score = 0.0
        for ep in extra_pairs:
            if ep.pair_id in absorbed_extra_pair_ids:
                continue
            rc = right_map.get(ep.right_clause_id or "")
            ok, score = _is_attachment_parse_issue_pair(lc, rc)
            if ok and score > best_score:
                best_ep = ep
                best_rc = rc
                best_score = score
        if not best_ep or not best_rc:
            continue

        absorbed_extra_pair_ids.add(best_ep.pair_id)
        pair_map[mp.pair_id] = MatchedPair(
            pair_id=mp.pair_id,
            left_clause_id=lc.clause_id,
            right_clause_id=best_rc.clause_id,
            match_type="attachment_parse_issue_pair",
            match_score=round(best_score, 4),
            match_confidence=0.50,
            need_human_review=True,
        )
        pair_map[best_ep.pair_id] = MatchedPair(
            pair_id=best_ep.pair_id,
            left_clause_id=None,
            right_clause_id=best_rc.clause_id,
            match_type="__absorbed__",
            match_score=0.0,
            match_confidence=0.0,
            need_human_review=False,
        )
        stats["paired_count"] += 1
        if len(stats["examples"]) < 10:
            stats["examples"].append({
                "missing_pair_id": mp.pair_id,
                "extra_pair_id": best_ep.pair_id,
                "left_clause_id": lc.clause_id,
                "right_clause_id": best_rc.clause_id,
                "left_clause_no": lc.clause_no,
                "right_clause_no": best_rc.clause_no,
                "left_page": lc.page_start,
                "right_page": best_rc.page_start,
                "score": round(best_score, 4),
                "left_text_preview": (lc.text or "")[:100],
                "right_text_preview": (best_rc.text or "")[:100],
            })

    new_pairs = [
        pair_map.get(p.pair_id, p)
        for p in pairs
        if pair_map.get(p.pair_id, p).match_type != "__absorbed__"
    ]
    if stats["paired_count"]:
        logger.info(f"附件解析异常归并: {stats['paired_count']} 对")
    return new_pairs, stats


def _is_attachment_parse_issue_pair(left_clause: ClauseBlock | None, right_clause: ClauseBlock | None) -> tuple[bool, float]:
    if not left_clause or not right_clause:
        return False, 0.0
    if not _is_attachment_body_like(left_clause) or not _is_attachment_body_like(right_clause):
        return False, 0.0
    if not _same_attachment_key(left_clause, right_clause):
        return False, 0.0
    if not _page_near_ranges(left_clause, right_clause, threshold=2):
        return False, 0.0

    l_text = _body_text_for_compare(left_clause.text or "")
    r_text = _body_text_for_compare(right_clause.text or "")
    if len(l_text) < 120 or len(r_text) > 120:
        return False, 0.0
    if not _looks_like_signature_or_title_only(right_clause):
        return False, 0.0
    title_score = similarity(left_clause.title or left_clause.clause_no or "", right_clause.title or right_clause.clause_no or "")
    return True, max(0.78, min(0.88, title_score))


def _is_attachment_body_like(clause: ClauseBlock | None) -> bool:
    if not clause:
        return False
    no = _canonical_clause_no(clause.clause_no or "")
    role = getattr(clause, "block_role", None) or ""
    path = getattr(clause, "clause_path", []) or []
    text = (clause.text or "").strip()
    return (
        no.startswith("附件")
        or role.startswith("appendix")
        or any(str(item).startswith("附件") for item in path)
        or text.startswith("附件")
    )


def _same_attachment_key(a: ClauseBlock, b: ClauseBlock) -> bool:
    a_no = _canonical_clause_no(a.clause_no or "")
    b_no = _canonical_clause_no(b.clause_no or "")
    if a_no and b_no and a_no == b_no and a_no.startswith("附件"):
        return True
    a_title = normalize_for_compare(a.title or a.text or "")
    b_title = normalize_for_compare(b.title or b.text or "")
    return bool(a_title and b_title and (a_title[:30] in b_title or b_title[:30] in a_title))


def _looks_like_signature_or_title_only(clause: ClauseBlock) -> bool:
    text = (clause.text or "").strip()
    norm = normalize_for_compare(text)
    if len(norm) <= 40:
        return True
    hits = sum(1 for kw in ("发包人", "承包人", "盖章", "签章", "法定代表人", "授权代表") if kw in text)
    return hits >= 2 and len(norm) <= 140


def _is_non_body_signature_block(clause: ClauseBlock) -> bool:
    """签署/盖章信息不是正文条款补救匹配候选，但仍保留给输出层复核。"""
    role = (getattr(clause, "block_role", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    no = (getattr(clause, "clause_no", None) or "").strip()
    norm = normalize_for_compare(text)
    if role == "signature":
        return True
    if no:
        return False
    signature_hits = sum(
        1 for kw in (
            "本页为签署页", "发包人盖章", "承包人盖章", "发包人：", "承包人：",
            "发包人:", "承包人:", "法定代表人", "授权代表", "纳税人身份",
            "开户银行", "账号：", "账号:",
        )
        if kw in text
    )
    if signature_hits >= 2:
        return True
    compact_hits = sum(1 for kw in ("发包人", "承包人", "盖章", "法定代表人", "授权代表") if kw in norm)
    return compact_hits >= 3 and len(norm) <= 300


def _repair_unmatched_contained_by_matched(
    pairs: list[MatchedPair],
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
) -> tuple[list[MatchedPair], dict]:
    """
    修复落单条款已被对侧已匹配长块覆盖的情况。

    与 _repair_covered_by_parent 不同，这里不要求明确父子编号关系，专门处理
    OCR/文本切分粒度不同造成的短标题、续段、局部条款落单。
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
        if direction == "missing_left_contained_by_right":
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
                "child_text_preview": (child.text or "")[:100],
                "parent_text_preview": (parent.text or "")[:100],
            })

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
            ok, score, reason = _is_unmatched_contained_by_matched(child, parent, sibling)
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
            _record("missing_left_contained_by_right", child, best_parent, mp, best_score, best_reason)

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
            ok, score, reason = _is_unmatched_contained_by_matched(child, parent, sibling)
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
            _record("extra_right_contained_by_left", child, best_parent, ep, best_score, best_reason)

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(
            f"长块覆盖修复: {stats['covered_count']} 条 "
            f"(missing={stats['missing_covered']} extra={stats['extra_covered']})"
        )
    return new_pairs, stats


def _is_unmatched_contained_by_matched(
    child: ClauseBlock,
    parent: ClauseBlock,
    sibling: ClauseBlock,
) -> tuple[bool, float, str]:
    if not _page_near_ranges(child, parent, threshold=1):
        return False, 0.0, "far_page"
    if not _safe_same_region(child, parent):
        return False, 0.0, "different_region"

    c_role = getattr(child, "block_role", None) or "unknown"
    p_role = getattr(parent, "block_role", None) or "unknown"
    if {c_role, p_role} == {"appendix_toc", "appendix_body"}:
        return False, 0.0, "toc_body_mismatch"

    coverage, coverage_reason = _text_coverage_score(child, parent)
    if coverage <= 0:
        return False, 0.0, coverage_reason

    relation, relation_reason = _loose_relation_score(child, parent, sibling)
    if relation <= 0:
        return False, 0.0, relation_reason

    score = min(0.90, coverage * 0.7 + relation * 0.3)
    min_required = 0.70 if len(normalize_for_compare(child.text or "")) <= 120 else 0.76
    if score < min_required:
        return False, score, "below_threshold"
    return True, score, f"{relation_reason}+{coverage_reason}"


def _loose_relation_score(child: ClauseBlock, parent: ClauseBlock, sibling: ClauseBlock) -> tuple[float, str]:
    child_text = normalize_for_compare(child.text or "")
    parent_text = normalize_for_compare(parent.text or "")
    sibling_text = normalize_for_compare(sibling.text or "")
    child_title = normalize_for_compare(child.title or "")
    c_no = _canonical_clause_no(child.clause_no or "")
    p_no = _canonical_clause_no(parent.clause_no or "")
    s_no = _canonical_clause_no(sibling.clause_no or "")

    if not child_text or not parent_text:
        return 0.0, "empty_text"

    declared_parent = _canonical_clause_no(getattr(child, "parent_no", None) or "")
    inferred_parent = _canonical_clause_no(get_parent_clause_no(c_no) or "")
    if p_no and p_no in {declared_parent, inferred_parent}:
        return 0.92, "direct_parent"
    if s_no and s_no in {declared_parent, inferred_parent}:
        return 0.88, "matched_sibling_parent"

    if c_no and (c_no in parent_text or p_no.startswith(c_no + ".") or s_no.startswith(c_no + ".")):
        return 0.82, "clause_no_in_matched_block"

    if child_title and len(child_title) >= 8 and child_title in parent_text:
        return 0.84, "title_in_matched_block"

    probe = _core_probe(child_text)
    if probe and len(probe) >= 16 and probe in parent_text:
        return 0.84, "core_text_in_matched_block"

    if not c_no and child_text in parent_text:
        return 0.82, "unnumbered_text_in_matched_block"

    if _page_near_ranges(child, sibling, threshold=1) and sibling_text:
        sibling_coverage, _ = _text_coverage_score(sibling, parent)
        if sibling_coverage >= 0.70:
            return 0.76, "near_matched_sibling_same_block"

    return 0.0, "no_loose_relation"


def _is_repairable_unmatched_pair(
    lc: ClauseBlock,
    rc: ClauseBlock,
) -> tuple[bool, float, str]:
    """判断一组落单 missing/extra 是否可能是同一条款的镜像误拆。"""
    if not _safe_same_region(lc, rc):
        return False, 0.0, "different_region"
    if not _page_near_ranges(lc, rc, threshold=2):
        return False, 0.0, "far_page"

    l_role = getattr(lc, "block_role", None) or "unknown"
    r_role = getattr(rc, "block_role", None) or "unknown"
    if {l_role, r_role} == {"appendix_toc", "appendix_body"}:
        return False, 0.0, "toc_body_mismatch"

    l_no = _canonical_clause_no(lc.clause_no or "")
    r_no = _canonical_clause_no(rc.clause_no or "")
    same_no = bool(l_no and r_no and l_no == r_no)
    l_parent_path = tuple(_parent_path(lc))
    r_parent_path = tuple(_parent_path(rc))
    same_parent = bool(l_parent_path and r_parent_path and l_parent_path == r_parent_path)
    title_sim = similarity(lc.title or "", rc.title or "")
    text_sim = similarity(lc.text or "", rc.text or "")
    coverage, coverage_reason = _mutual_visible_coverage_score(lc, rc)

    # 弱编号必须有同父路径或较强文本证据，避免重新引入跨章节错配。
    if (_is_local_repeated_no(l_no) or _is_local_repeated_no(r_no)) and not same_parent:
        if text_sim < 0.88 and coverage < 0.86:
            return False, 0.0, "weak_no_without_parent_context"

    if same_no and (same_parent or title_sim >= 0.75 or text_sim >= 0.68 or coverage >= 0.72):
        score = max(0.72, text_sim * 0.75 + title_sim * 0.15 + coverage * 0.10)
        return True, min(0.88, score), f"same_no+{coverage_reason}"

    if same_parent and (text_sim >= 0.78 or coverage >= 0.82):
        score = max(text_sim, coverage)
        return True, min(0.86, score), f"same_parent+{coverage_reason}"

    if text_sim >= 0.88 or coverage >= 0.88:
        score = max(text_sim, coverage)
        return True, min(0.86, score), coverage_reason

    return False, 0.0, "insufficient_similarity"


def _mutual_visible_coverage_score(
    left: ClauseBlock,
    right: ClauseBlock,
) -> tuple[float, str]:
    """判断一侧 OCR 可见短文本是否被另一侧长文本覆盖。"""
    l_text = normalize_for_compare(left.text or "")
    r_text = normalize_for_compare(right.text or "")
    if not l_text or not r_text:
        return 0.0, "empty_text"

    short, long = (l_text, r_text) if len(l_text) <= len(r_text) else (r_text, l_text)
    if len(short) < 20:
        return 0.0, "short_text_too_short"

    if short in long:
        return 0.92 if len(short) >= 60 else 0.84, "visible_text_contained"

    probe = _core_probe(short)
    if len(probe) >= 20 and probe in long:
        return 0.86, "core_probe_contained"

    prefix = short[:100]
    if len(prefix) >= 40 and prefix in long:
        return 0.82, "visible_prefix_contained"

    return 0.0, "not_contained"


def _is_covered_by_parent_like(
    child: ClauseBlock,
    parent: ClauseBlock,
    sibling: ClauseBlock,
) -> tuple[bool, float, str]:
    """判断 child 是否疑似已包含在对方 parent 大块中。"""
    if not _safe_same_region(child, parent):
        same_parent_no = _canonical_clause_no(getattr(child, "parent_no", None) or "") == _canonical_clause_no(parent.clause_no or "")
        if not same_parent_no:
            return False, 0.0, "different_region"
    if not _safe_same_region(child, sibling):
        same_sibling_parent = _canonical_clause_no(getattr(child, "parent_no", None) or "") == _canonical_clause_no(sibling.clause_no or "")
        if not same_sibling_parent:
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
        relation_score, relation_reason = _contained_relation_score(child, parent, sibling)
    if relation_score <= 0:
        return False, 0.0, "no_parent_relation"

    coverage_score, coverage_reason = _text_coverage_score(child, parent)
    if coverage_score <= 0:
        return False, 0.0, "no_text_coverage"

    final_score = min(0.95, max(relation_score, coverage_score) * 0.45 + coverage_score * 0.55)
    min_required = 0.68 if len(normalize_for_compare(child.text or "")) < 80 else 0.76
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
    if path and re.match(r"^[一二三四五六七八九十百]+$", str(path[0])):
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

    if declared_parent and parent_no and declared_parent == _canonical_clause_no(getattr(parent, "parent_no", None) or ""):
        return 0.82, "same_declared_parent"

    parent_text = normalize_for_compare(parent.text or "")
    if child_no and child_no in parent_text:
        return 0.78, "child_no_in_parent_text"

    child_title = normalize_for_compare(child.title or "")
    if child_title and len(child_title) >= 12 and child_title in parent_text:
        return 0.82, "child_title_in_parent_text"

    child_text = normalize_for_compare(child.text or "")
    child_probe = _core_probe(child_text)
    if child_probe and len(child_probe) >= 12 and child_probe in parent_text:
        return 0.80, "child_probe_in_parent_text"

    # 11 / 12 / 13 这类父标题可被 11.1 / 12.1 / 13.1 所在大块覆盖。
    if re.match(r"^\d{1,2}$", child_no) and (
        parent_no.startswith(child_no + ".") or sibling_no.startswith(child_no + ".")
    ):
        return 0.76, "integer_parent_title_covered_by_child_block"

    return 0.0, "no_relation"


def _contained_relation_score(
    child: ClauseBlock,
    parent: ClauseBlock,
    sibling: ClauseBlock,
) -> tuple[float, str]:
    """
    父子编号缺失时的保守关系判断。

    扫描 OCR 常把续段或短条款合入邻近大块；这类块未必有 parent_no。只在同页/近页、
    同区域，且文本覆盖证据强时，允许按“已被长块覆盖”归并。
    """
    if not _page_near_ranges(child, parent, threshold=1):
        return 0.0, "contained_far_page"

    c_no = _canonical_clause_no(child.clause_no or "")
    p_no = _canonical_clause_no(parent.clause_no or "")
    s_no = _canonical_clause_no(sibling.clause_no or "")
    child_text = normalize_for_compare(child.text or "")
    parent_text = normalize_for_compare(parent.text or "")
    sibling_text = normalize_for_compare(sibling.text or "")
    if not child_text or not parent_text:
        return 0.0, "contained_empty_text"

    coverage_score, coverage_reason = _text_coverage_score(child, parent)
    if coverage_score < 0.82:
        return 0.0, f"contained_low_coverage:{coverage_reason}"

    # 无编号续段：文本被对侧已匹配大块覆盖，且同侧 sibling 与该大块已匹配。
    if not c_no:
        return min(0.84, coverage_score), "unnumbered_continuation_covered"

    # 短标题/父标题：自身正文很短，被对方大块标题或正文覆盖。
    if len(child_text) <= 80:
        if child_text in parent_text or (normalize_for_compare(child.title or "") and normalize_for_compare(child.title or "") in parent_text):
            return min(0.84, coverage_score), "short_clause_contained"

    # 同页相邻续段：child 与同侧已匹配 sibling 语义上邻近，且 child 文本出现在对侧 parent。
    if _page_near_ranges(child, sibling, threshold=1):
        if len(_core_probe(child_text)) >= 20 and _core_probe(child_text) in parent_text:
            return min(0.82, coverage_score), "neighbor_continuation_covered"

    # 编号被 OCR 合并进长块正文，但 parent/sibling 编号未体现父子关系。
    if c_no and (c_no in parent_text or c_no in p_no or c_no in s_no):
        return min(0.80, coverage_score), "clause_no_or_text_contained"

    if sibling_text and similarity(sibling_text[:300], parent_text[:500]) >= 0.72:
        return min(0.78, coverage_score), "matched_neighbor_same_block"

    return 0.0, "contained_no_relation"


def _text_coverage_score(child: ClauseBlock, parent: ClauseBlock) -> tuple[float, str]:
    child_text = _body_text_for_compare(child.text or "")
    parent_text = _body_text_for_compare(parent.text or "")
    child_title = normalize_for_compare(child.title or "")
    if not child_text or not parent_text:
        return 0.0, "empty_text"

    if len(child_text) <= 40:
        probe = child_title or child_text
        if probe and probe in parent_text:
            return 0.92, "short_title_contained"
        if child_text in parent_text:
            return 0.90, "short_text_contained"

    if len(child_text) <= 120 and child_text in parent_text:
        return 0.90, "child_text_contained"

    for probe in _core_probe_variants(child_text, child.title or ""):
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
    cleaned = re.sub(r"^(?:第[一二三四五六七八九十百]+条|附件[一二三四五六七八九十\d-]+|\d{1,3}(?:\.\d{1,3})+|[（(]?\d{1,3}[）)]?|[一二三四五六七八九十]+)[.、:：\s]?", "", text)
    if len(cleaned) < 20:
        return cleaned
    return cleaned[:120]


def _core_probe_variants(text: str, title: str = "") -> list[str]:
    """生成用于覆盖判断的核心片段候选。

    结构化 OCR 有时保留正文、不保留标题，而文本型 PDF 会把编号+标题+正文
    拼在同一个 ClauseBlock 里，例如 ``37.争议 发包人与承包人...``。
    只用 _core_probe 会得到 ``争议发包人与...``，无法命中对侧大块里的
    ``发包人与...``。这里额外生成“去掉标题词后的正文片段”。
    """
    norm_text = normalize_for_compare(text or "")
    norm_title = normalize_for_compare(title or "")
    probes: list[str] = []

    first = _core_probe(norm_text)
    if first:
        probes.append(first)

    title_core = _core_probe(norm_title)
    candidates = [norm_title, title_core]
    for candidate in candidates:
        candidate = (candidate or "").strip()
        if not candidate:
            continue
        if norm_text.startswith(candidate):
            stripped = norm_text[len(candidate):].strip()
        elif first.startswith(candidate):
            stripped = first[len(candidate):].strip()
        else:
            continue
        if stripped:
            probes.append(stripped[:120])

    # 兜底：如果开头是很短的中文标题词，后面紧跟明显正文，也给一个去标题候选。
    # 例如“争议发包人与承包人...”“合同生效与终止双方在协议书中...”
    m = re.match(r"^[一二三四五六七八九十百\w]{2,12}(?=(发包人|承包人|双方|合同|工程|本合同|当事人))", first)
    if m:
        stripped = first[m.end():].strip()
        if stripped:
            probes.append(stripped[:120])

    deduped: list[str] = []
    seen: set[str] = set()
    for probe in probes:
        if probe and probe not in seen:
            seen.add(probe)
            deduped.append(probe)
    return deduped


def _body_text_for_compare(text: str) -> str:
    """比较正文时去掉签署页尾巴，避免合同份数等短条款被签署信息稀释。"""
    raw = text or ""
    markers = [
        "(本页为签署页",
        "（本页为签署页",
        "本页为签署页",
        "\n发包人:",
        "\n发包人：",
    ]
    cut = len(raw)
    for marker in markers:
        idx = raw.find(marker)
        if idx >= 0:
            cut = min(cut, idx)
    return normalize_for_compare(raw[:cut].strip())

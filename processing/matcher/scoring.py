from __future__ import annotations

"""Scoring and context helpers for clause matching."""

import re
from typing import Optional

from pmod.models.schemas import ClauseBlock
from pmod.utils.text_utils import (
    similarity,
    normalize_for_compare,
    is_weak_clause_no,
)

__all__ = [
    "canonical_clause_no",
    "clause_identity_key",
    "effective_path",
    "has_same_parent_context",
    "is_local_repeated_no",
    "is_near_page",
    "is_toc_like",
    "page_proximity_score",
    "parent_path",
    "same_clause_no",
    "score_pair",
    "score_pair_detailed",
    "score_to_confidence",
    "text_fingerprint",
]

_TOC_KEYWORDS = ["目录", "附件目录", "contents", "index", "附件清单", "附件列表"]
_TOC_ENTRY_MAX_LEN = 50
_HIGH_TEXT_SIMILARITY = 0.90
_NEAR_PAGE_THRESHOLD = 2

# 顶层分部编号，比较 clause_path 时忽略
_TOP_LEVEL_PART_RE = re.compile(r'^第[一二三四五六七八九十百]+部分$')


# ── 上下文评分 ────────────────────────────────────────────────────────────────

def effective_path(path: list[str]) -> list[str]:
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
    l_path = effective_path(getattr(lc, 'clause_path', []) or [])
    r_path = effective_path(getattr(rc, 'clause_path', []) or [])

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


def has_same_parent_context(lc: ClauseBlock, rc: ClauseBlock) -> bool:
    """弱编号/局部重复编号高置信匹配必须依赖非空且一致的父路径。"""
    l_ctx = tuple(parent_path(lc))
    r_ctx = tuple(parent_path(rc))
    return bool(l_ctx and r_ctx and l_ctx == r_ctx)


def is_local_repeated_no(clause_no: str) -> bool:
    """matcher 统一使用 text_utils.is_weak_clause_no 的弱编号口径。"""
    no = canonical_clause_no(clause_no)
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


def canonical_clause_no(clause_no: str) -> str:
    """Normalize harmless numbering variants for matcher comparisons."""
    no = (clause_no or "").strip()
    return (
        no.replace("（", "(")
        .replace("）", ")")
        .rstrip("、．. ")
    )


def same_clause_no(l_no: str, r_no: str) -> bool:
    return bool(l_no and r_no and canonical_clause_no(l_no) == canonical_clause_no(r_no))


def clause_identity_key(clause: ClauseBlock) -> tuple:
    """Clause id can repeat for OCR fallback blocks, so include page and source block identity."""
    return (
        clause.clause_id,
        clause.source_file,
        clause.page_start,
        clause.page_end,
        tuple(clause.source_blocks or []),
        text_fingerprint(clause.text or ""),
    )


def text_fingerprint(text: str, limit: int = 120) -> str:
    return normalize_for_compare(text or "")[:limit]


def is_toc_like(clause: ClauseBlock) -> bool:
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


def page_proximity_score(lc: ClauseBlock, rc: ClauseBlock) -> float:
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


def is_near_page(lc: ClauseBlock, rc: ClauseBlock, threshold: int = _NEAR_PAGE_THRESHOLD) -> bool:
    l_page = lc.page_start or 0
    r_page = rc.page_start or 0
    if not l_page or not r_page:
        return False
    return abs(l_page - r_page) <= threshold


# ── 综合评分 ──────────────────────────────────────────────────────────────────

def score_pair_detailed(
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
    same_no = same_clause_no(l_no, r_no)

    title_score = similarity(lc.title or "", rc.title or "")
    l_text = (lc.text or "")[:300]
    r_text = (rc.text or "")[:300]
    text_score = similarity(l_text, r_text)
    page_prox = page_proximity_score(lc, rc)
    length_sc = _length_score(lc, rc)

    # 目录项惩罚
    toc_penalty = 0.0
    if is_toc_like(lc):
        toc_penalty = 0.20
    elif is_toc_like(rc):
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
    no_is_local_repeated = is_local_repeated_no(l_no) or is_local_repeated_no(r_no)
    same_parent_context = has_same_parent_context(lc, rc)

    if (
        same_no
        and is_near_page(lc, rc)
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

    if one_side_very_short and title_or_no_match and not is_toc_like(lc) and not is_toc_like(rc):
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


def score_pair(lc: ClauseBlock, rc: ClauseBlock,
                context_stats: Optional[dict] = None) -> tuple[float, str]:
    score, mtype, _ = score_pair_detailed(lc, rc, context_stats)
    return score, mtype


def score_to_confidence(score: float) -> float:
    if score >= 0.90:
        return 0.95
    if score >= 0.80:
        return 0.85
    if score >= 0.70:
        return 0.75
    if score >= 0.65:
        return 0.65
    return 0.50



def parent_path(clause: ClauseBlock) -> list[str]:
    """Return parent clause path without top-level part labels."""
    path = getattr(clause, 'clause_path', []) or []
    if path and path[-1] == (clause.clause_no or "").strip():
        path = path[:-1]
    return effective_path(path)

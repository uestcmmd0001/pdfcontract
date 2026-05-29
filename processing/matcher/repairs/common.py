from __future__ import annotations

"""Shared predicates for matcher repair rounds."""

import re

from pmod.models.schemas import ClauseBlock
from pmod.processing.matcher.scoring import (
    canonical_clause_no,
    effective_path,
    has_same_parent_context,
    is_local_repeated_no,
    parent_path,
    same_clause_no,
    text_fingerprint,
)
from pmod.utils.text_utils import (
    similarity,
    normalize_for_compare,
    get_parent_clause_no,
)

def _has_explicit_parent_context(clause: ClauseBlock) -> bool:
    """弱编号只有在已有明确父路径时才允许进入父块覆盖修复。"""
    path = effective_path(getattr(clause, "clause_path", []) or [])
    no = canonical_clause_no(clause.clause_no or "")
    parent = canonical_clause_no(getattr(clause, "parent_no", None) or "")
    if parent:
        return True
    if no and path and canonical_clause_no(str(path[-1])) == no:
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

    orphan_no = canonical_clause_no(orphan.clause_no or "")
    opposite_no = canonical_clause_no(opposite_block.clause_no or "")
    orphan_parent = canonical_clause_no(getattr(orphan, "parent_no", None) or get_parent_clause_no(orphan_no) or "")
    opposite_parent = canonical_clause_no(getattr(opposite_block, "parent_no", None) or get_parent_clause_no(opposite_no) or "")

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

def _is_structure_title_candidate(clause: ClauseBlock) -> bool:
    text = _body_text_for_compare(clause.text or "")
    no = canonical_clause_no(clause.clause_no or "")
    if not text or len(text) > 80:
        return False
    if re.match(r"^第[一二三四五六七八九十百]+部分$", no):
        return True
    if re.match(r"^\d{1,2}$", no) and len(text) <= 40:
        return True
    return False

def _find_right_child_for_structure_title(title: ClauseBlock, right_clauses: list[ClauseBlock]) -> ClauseBlock | None:
    no = canonical_clause_no(title.clause_no or "")
    title_text = _body_text_for_compare(title.text or "")
    best = None
    best_score = 0.0
    is_top_part = bool(re.match(r"^第[一二三四五六七八九十百]+部分$", no))
    for rc in right_clauses:
        if not _page_near_ranges(title, rc, threshold=2):
            continue
        if _is_non_body_signature_block(rc):
            continue
        r_no = canonical_clause_no(rc.clause_no or "")
        r_parent = canonical_clause_no(getattr(rc, "parent_no", None) or get_parent_clause_no(r_no) or "")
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
    no = canonical_clause_no(clause.clause_no or "")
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

def _is_local_same_no_match(lc: ClauseBlock, rc: ClauseBlock) -> tuple[bool, float, str]:
    if not same_clause_no(lc.clause_no or "", rc.clause_no or ""):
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

def _is_attachment_body_like(clause: ClauseBlock | None) -> bool:
    if not clause:
        return False
    no = canonical_clause_no(clause.clause_no or "")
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
    a_no = canonical_clause_no(a.clause_no or "")
    b_no = canonical_clause_no(b.clause_no or "")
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
    c_no = canonical_clause_no(child.clause_no or "")
    p_no = canonical_clause_no(parent.clause_no or "")
    s_no = canonical_clause_no(sibling.clause_no or "")

    if not child_text or not parent_text:
        return 0.0, "empty_text"

    declared_parent = canonical_clause_no(getattr(child, "parent_no", None) or "")
    inferred_parent = canonical_clause_no(get_parent_clause_no(c_no) or "")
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

    l_no = canonical_clause_no(lc.clause_no or "")
    r_no = canonical_clause_no(rc.clause_no or "")
    same_no = bool(l_no and r_no and l_no == r_no)
    l_parent_path = tuple(parent_path(lc))
    r_parent_path = tuple(parent_path(rc))
    same_parent = bool(l_parent_path and r_parent_path and l_parent_path == r_parent_path)
    title_sim = similarity(lc.title or "", rc.title or "")
    text_sim = similarity(lc.text or "", rc.text or "")
    coverage, coverage_reason = _mutual_visible_coverage_score(lc, rc)

    # 弱编号必须有同父路径或较强文本证据，避免重新引入跨章节错配。
    if (is_local_repeated_no(l_no) or is_local_repeated_no(r_no)) and not same_parent:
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
        same_parent_no = canonical_clause_no(getattr(child, "parent_no", None) or "") == canonical_clause_no(parent.clause_no or "")
        if not same_parent_no:
            return False, 0.0, "different_region"
    if not _safe_same_region(child, sibling):
        same_sibling_parent = canonical_clause_no(getattr(child, "parent_no", None) or "") == canonical_clause_no(sibling.clause_no or "")
        if not same_sibling_parent:
            return False, 0.0, "different_sibling_region"
    if not _page_near_ranges(child, parent, threshold=2):
        return False, 0.0, "far_page"

    c_role = getattr(child, "block_role", None) or "unknown"
    p_role = getattr(parent, "block_role", None) or "unknown"
    if {c_role, p_role} == {"appendix_toc", "appendix_body"}:
        return False, 0.0, "toc_body_mismatch"

    c_no = canonical_clause_no(child.clause_no or "")
    p_no = canonical_clause_no(parent.clause_no or "")
    s_no = canonical_clause_no(sibling.clause_no or "")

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
    path = effective_path(getattr(clause, "clause_path", []) or [])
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

    inferred_parent = canonical_clause_no(get_parent_clause_no(child_no) or "")
    declared_parent = canonical_clause_no(getattr(child, "parent_no", None) or "")

    if parent_no and parent_no in {inferred_parent, declared_parent}:
        return 0.95, "direct_parent_no"

    if sibling_no and sibling_no in {inferred_parent, declared_parent}:
        return 0.88, "matched_sibling_is_parent"

    if parent_no and child_no.startswith(parent_no + "."):
        return 0.90, "decimal_child_of_parent"

    if declared_parent and parent_no and declared_parent == canonical_clause_no(getattr(parent, "parent_no", None) or ""):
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

    c_no = canonical_clause_no(child.clause_no or "")
    p_no = canonical_clause_no(parent.clause_no or "")
    s_no = canonical_clause_no(sibling.clause_no or "")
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

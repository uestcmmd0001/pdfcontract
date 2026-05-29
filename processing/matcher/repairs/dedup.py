from __future__ import annotations

"""Same-side duplicate repair rounds."""

import logging

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext
from pmod.processing.matcher.repairs.common import (
    _body_text_for_compare,
)
from pmod.processing.matcher.scoring import canonical_clause_no, text_fingerprint

logger = logging.getLogger("pdf_compare")

def _repair_duplicate_unmatched_blocks(ctx: MatchContext) -> None:
    """同侧同页同文本的无编号 OCR 块只保留一条复核项，其余归并。"""
    pairs = ctx.pairs
    left_map = ctx.left_map
    right_map = ctx.right_map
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
        fp = text_fingerprint(clause.text or "", limit=200)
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
    ctx.pairs = new_pairs
    ctx.round_stats["duplicate_unmatched"] = stats

def _repair_duplicate_unmatched_against_matched(ctx: MatchContext) -> None:
    """剩余落单块若与同侧已匹配块同编号同文本，则视为分页/重复标题残留。"""
    pairs = ctx.pairs
    left_map = ctx.left_map
    right_map = ctx.right_map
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
    ctx.pairs = new_pairs
    ctx.round_stats["matched_duplicate"] = stats

def _same_side_duplicate_key(clause: ClauseBlock | None) -> tuple[str, str] | None:
    if not clause:
        return None
    no = canonical_clause_no(clause.clause_no or "")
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

from __future__ import annotations

"""Attachment parse-issue repair round."""

import logging

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext
from pmod.processing.matcher.repairs.common import (
    _body_text_for_compare,
    _is_attachment_body_like,
    _looks_like_signature_or_title_only,
    _page_near_ranges,
    _same_attachment_key,
)
from pmod.utils.text_utils import similarity

logger = logging.getLogger("pdf_compare")

def _repair_attachment_parse_issue_pairs(ctx: MatchContext) -> None:
    """附件同名一缺一增但一侧只有标题/盖章时，合并为解析异常对。"""
    pairs = ctx.pairs
    left_map = ctx.left_map
    right_map = ctx.right_map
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
    ctx.pairs = new_pairs
    ctx.round_stats["attachment_issue"] = stats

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

from __future__ import annotations

"""Duplicate clause-number repair round."""

import re
import logging

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext
from pmod.processing.matcher.repairs.common import (
    _mutual_visible_coverage_score,
    _page_near_ranges,
    _safe_same_region,
)
from pmod.processing.matcher.scoring import (
    canonical_clause_no,
    has_same_parent_context,
    is_toc_like,
    page_proximity_score,
    same_clause_no,
    score_pair_detailed,
    score_to_confidence,
)
from pmod.utils.text_utils import similarity, normalize_for_compare

logger = logging.getLogger("pdf_compare")

def _resolve_duplicate_candidates(ctx: MatchContext) -> None:
    """对存在重复 clause_no 的匹配对，重新评估是否选错了候选。"""
    pairs = ctx.pairs
    left_clauses = ctx.left_clauses
    right_clauses = ctx.right_clauses
    left_no_index = ctx.left_no_index
    match_threshold = ctx.match_threshold
    high_confidence_threshold = ctx.high_confidence_threshold
    left_map = ctx.left_map
    right_map = ctx.right_map

    duplicate_nos = {no for no, lst in left_no_index.items() if len(lst) > 1}
    if not duplicate_nos:
        ctx.resolution_examples = []
        return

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
            base_score, mtype, breakdown = score_pair_detailed(cand, rc)
            page_bonus = page_proximity_score(cand, rc) * 0.15
            same_parent_bonus = 0.18 if has_same_parent_context(cand, rc) else 0.0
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

            current_score, _, current_breakdown = score_pair_detailed(lc, rc)
            current_breakdown["page_bonus"] = round(page_proximity_score(lc, rc) * 0.15, 4)
            current_breakdown["same_parent_bonus"] = round(0.18 if has_same_parent_context(lc, rc) else 0.0, 4)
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
                    "chosen_is_toc_like": is_toc_like(best_cand),
                    "chosen_score_breakdown": best_breakdown,
                    "rejected_candidate_id": lc.clause_id,
                    "rejected_page": lc.page_start,
                    "rejected_is_toc_like": is_toc_like(lc),
                    "rejected_score_breakdown": current_breakdown,
                    "reason": "目录条目惩罚+页码接近度" if is_toc_like(lc) else "页码接近度更优",
                })
                new_match_conf = score_to_confidence(best_score)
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
                    "new_left_clause_id": best_cand.clause_id,
                    "replaced_in_pair": pair.pair_id,
                    "target_right_clause_id": pair.right_clause_id,
                    "reason": "duplicate_candidate_reassigned",
                }

    updated_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    updated_pairs = _release_reassigned_missing_placeholders(
        updated_pairs,
        moved_left_ids,
        left_map,
        resolution_examples,
    )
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
            **{k: v for k, v in info.items() if k != "new_left_clause_id"},
        })
    ctx.pairs = updated_pairs
    ctx.resolution_examples = resolution_examples

def _release_reassigned_missing_placeholders(
    pairs: list[MatchedPair],
    moved_left_ids: dict[str, dict],
    left_map: dict[str, ClauseBlock],
    resolution_examples: list[dict],
) -> list[MatchedPair]:
    """
    Duplicate repair can move a matched pair from old_left -> new_left. When
    new_left was previously emitted as missing_in_right, that missing placeholder
    must become old_left; otherwise later repair rounds see the same new_left as
    both matched and missing and may produce duplicate pairs.
    """
    if not moved_left_ids:
        return pairs

    released_by_new_left = {
        info.get("new_left_clause_id"): (old_left_id, info)
        for old_left_id, info in moved_left_ids.items()
        if info.get("new_left_clause_id")
    }
    existing_missing_left_ids = {
        p.left_clause_id for p in pairs
        if p.match_type == "missing_in_right" and p.left_clause_id
    }

    updated: list[MatchedPair] = []
    replaced_old_left_ids: set[str] = set()
    for pair in pairs:
        if (
            pair.match_type == "missing_in_right"
            and pair.left_clause_id in released_by_new_left
        ):
            old_left_id, info = released_by_new_left[pair.left_clause_id]
            if old_left_id not in existing_missing_left_ids:
                updated.append(MatchedPair(
                    pair_id=pair.pair_id,
                    left_clause_id=old_left_id,
                    right_clause_id=None,
                    match_type="missing_in_right",
                    match_score=0.0,
                    match_confidence=0.0,
                    need_human_review=True,
                ))
                replaced_old_left_ids.add(old_left_id)
                resolution_examples.append({
                    "released_left_clause_id": old_left_id,
                    "released_left_clause_no": getattr(left_map.get(old_left_id), "clause_no", None),
                    "released_left_page": getattr(left_map.get(old_left_id), "page_start", None),
                    **{k: v for k, v in info.items() if k != "new_left_clause_id"},
                })
                continue
        updated.append(pair)

    for old_left_id in replaced_old_left_ids:
        moved_left_ids.pop(old_left_id, None)
    return updated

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
        if not same_clause_no(lc.clause_no or "", rc.clause_no or ""):
            continue
        if not _page_near_ranges(lc, rc, threshold=1):
            continue
        if _safe_same_region(lc, rc) or has_same_parent_context(lc, rc):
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
        l_no = canonical_clause_no(lc.clause_no or "")
        if not l_no:
            continue
        for rc in right_clauses:
            if rc.clause_id in matched_right_ids:
                continue
            if not same_clause_no(l_no, rc.clause_no or ""):
                continue
            if not _page_near_ranges(lc, rc, threshold=1):
                continue
            if not _safe_same_region(lc, rc) and not has_same_parent_context(lc, rc):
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
    if not same_clause_no(current.clause_no or "", target.clause_no or ""):
        return False

    current_page_gap = abs((current.page_start or 0) - (target.page_start or 0))
    challenger_page_gap = abs((challenger.page_start or 0) - (target.page_start or 0))
    if current_page_gap > 1:
        return False
    if challenger_page_gap <= current_page_gap:
        return False

    if not (_safe_same_region(current, target) or has_same_parent_context(current, target)):
        return False

    current_text = normalize_for_compare(current.text or "")
    target_text = normalize_for_compare(target.text or "")
    text_score = similarity(current_text[:500], target_text[:500])
    coverage, _ = _mutual_visible_coverage_score(current, target)

    if max(text_score, coverage) >= 0.58:
        return challenger_score - current_score <= 0.18
    return challenger_score - current_score <= 0.08

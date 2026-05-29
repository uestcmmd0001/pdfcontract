from __future__ import annotations

"""Local unmatched repair rounds."""

import logging

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext
from pmod.processing.matcher.repairs.common import (
    _is_local_same_no_match,
    _is_non_body_signature_block,
    _mutual_visible_coverage_score,
    _page_near_ranges,
    _safe_same_region,
)
from pmod.processing.matcher.scoring import (
    effective_path,
    is_local_repeated_no,
    parent_path,
    same_clause_no,
    score_to_confidence,
)
from pmod.utils.text_utils import similarity

logger = logging.getLogger("pdf_compare")

def _match_weak_locally(ctx: MatchContext) -> None:
    """
    第四轮：弱编号局部匹配。

    对仍然 missing 的弱编号左侧条款，只在同一父路径下的 extra 右侧条款里找匹配。
    不参与全局竞争，彻底消除跨章节错配。
    """
    pairs = ctx.pairs
    match_threshold = ctx.match_threshold
    left_map = ctx.left_map
    right_map = ctx.right_map

    missing_pairs = {p.pair_id: p for p in pairs if p.match_type == "missing_in_right" and p.left_clause_id}
    extra_pairs = {p.pair_id: p for p in pairs if p.match_type == "extra_in_right" and p.right_clause_id}

    # 只处理弱编号的 missing
    weak_missing = {}
    for pid, p in missing_pairs.items():
        lc = left_map.get(p.left_clause_id)
        if lc and is_local_repeated_no(lc.clause_no or ""):
            weak_missing[pid] = p

    if not weak_missing:
        ctx.round_stats["weak_local"] = {"matched_count": 0, "examples": []}
        return

    # 建立 extra 右侧条款的父路径索引
    # parent_path_key -> [right_clause_id]
    extra_by_parent: dict[str, list[str]] = {}
    for p in extra_pairs.values():
        rc = right_map.get(p.right_clause_id)
        if not rc:
            continue
        ppath = tuple(parent_path(rc))
        extra_by_parent.setdefault(ppath, []).append(p.right_clause_id)

    stats = {"matched_count": 0, "examples": []}
    pair_map = {p.pair_id: p for p in pairs}
    absorbed_right_ids: set[str] = set()

    for pid, mp in weak_missing.items():
        lc = left_map.get(mp.left_clause_id)
        if not lc:
            continue

        l_ppath = tuple(parent_path(lc))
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
            match_confidence=score_to_confidence(best_score),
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

    ctx.pairs = new_pairs
    ctx.round_stats["weak_local"] = stats

def _match_appendix_locally(ctx: MatchContext) -> None:
    """
    附件内局部编号修复。

    附件正文里 1/2/3/4 这类编号高度重复，但同一附件、同页/邻页、文本高度
    相似时应优先恢复精确配对。允许从 covered_by_parent 中释放被错误占用的右侧
    条款，解决附件父块误吸收子条款的问题。
    """
    pairs = ctx.pairs
    right_clauses = ctx.right_clauses
    match_threshold = ctx.match_threshold
    left_map = ctx.left_map
    right_map = ctx.right_map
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
            match_confidence=score_to_confidence(best_score),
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
    ctx.pairs = new_pairs
    ctx.round_stats["appendix_local"] = stats

def _is_appendix_local_clause(clause: ClauseBlock) -> bool:
    role = getattr(clause, "block_role", None) or ""
    path = effective_path(getattr(clause, "clause_path", []) or [])
    in_appendix = any(str(item).startswith("附件") for item in path)
    return in_appendix or role in ("appendix_body", "table")

def _is_appendix_local_match(lc: ClauseBlock, rc: ClauseBlock) -> tuple[bool, float, str]:
    if not _page_near_ranges(lc, rc, threshold=1):
        return False, 0.0, "far_page"
    if not same_clause_no(lc.clause_no or "", rc.clause_no or ""):
        return False, 0.0, "different_no"
    if not _safe_same_region(lc, rc):
        return False, 0.0, "different_region"
    text_score = similarity(lc.text or "", rc.text or "")
    coverage, coverage_reason = _mutual_visible_coverage_score(lc, rc)
    score = max(text_score, coverage)
    if score >= 0.82:
        return True, min(0.95, score), coverage_reason
    return False, score, "low_similarity"

def _repair_local_same_no_unmatched(ctx: MatchContext) -> None:
    """优先修复同页/近页、同编号的正文落单块。"""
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
            match_confidence=min(0.85, score_to_confidence(best_score)),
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
    ctx.pairs = new_pairs
    ctx.round_stats["local_same_no"] = stats

from __future__ import annotations

"""Hierarchy, coverage, and containment repair rounds."""

import logging
from typing import Optional

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext
from pmod.processing.matcher.repairs.common import (
    _body_text_for_compare,
    _find_right_child_for_structure_title,
    _has_explicit_parent_context,
    _is_covered_by_parent_like,
    _is_non_body_signature_block,
    _is_orphan_clause_covered_by_opposite_block,
    _is_repairable_unmatched_pair,
    _is_structure_title_candidate,
    _is_unmatched_contained_by_matched,
)
from pmod.processing.matcher.scoring import (
    is_local_repeated_no,
    score_pair_detailed,
    score_to_confidence,
)

logger = logging.getLogger("pdf_compare")

def _merge_parent_children(ctx: MatchContext) -> None:
    """
    第三轮：父子粒度归并。

    处理两种情况：
    A. left 是父条款（如 11），right 有多个子条款（11.1/11.2/11.3）→ 合并 right 子条款后与 left 匹配
    B. right 是父条款（如 11），left 有多个子条款（11.1/11.2/11.3）→ 合并 left 子条款后与 right 匹配

    只处理 block_role=body_clause 的条款，不处理 table/signature/appendix_body/appendix_toc。
    """
    pairs = ctx.pairs
    left_clauses = ctx.left_clauses
    right_clauses = ctx.right_clauses
    match_threshold = ctx.match_threshold
    left_map = ctx.left_map
    right_map = ctx.right_map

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
        score, mtype, _ = score_pair_detailed(lc, merged_rc)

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
                match_confidence=score_to_confidence(score),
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
        score, mtype, _ = score_pair_detailed(merged_lc, rc)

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
                        match_confidence=score_to_confidence(score),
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

    ctx.pairs = new_pairs
    ctx.round_stats["merge"] = merge_stats

def _repair_covered_by_parent(ctx: MatchContext) -> None:
    """
    保守修复：missing/extra 子条款已被对方已匹配父块覆盖。

    这不是重新全局匹配，只处理当前已经未匹配的项，且候选仅来自对方已经
    匹配成功的条款，避免把弱编号重新放回全局竞争。
    """
    pairs = ctx.pairs
    left_map = ctx.left_map
    right_map = ctx.right_map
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
                match_confidence=min(0.85, score_to_confidence(best_score)),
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
                match_confidence=min(0.85, score_to_confidence(best_score)),
                need_human_review=True,
            )
            _record("extra_right_covered_by_left_parent", child, best_parent, ep, best_score, best_reason)

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(
            f"父块覆盖修复: {stats['covered_count']} 条 "
            f"(missing={stats['missing_covered']} extra={stats['extra_covered']})"
        )
    ctx.pairs = new_pairs
    ctx.round_stats["covered_by_parent"] = stats

def _repair_unmatched_mirrors(ctx: MatchContext) -> None:
    """
    保守修复剩余 missing/extra 镜像项。

    只在“同编号/近页/同区域/文本高度相似或可见文本覆盖”同时成立时，把一对
    missing_in_right + extra_in_right 合并为 repaired_unmatched_pair。它不会参与
    全局竞争，只处理已经落单的项，避免重新制造弱编号错配。
    """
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
    ctx.pairs = new_pairs
    ctx.round_stats["mirror_repair"] = stats

def _repair_left_child_covered_by_right_block(ctx: MatchContext) -> None:
    """任一侧落单子条款内容被对侧相邻父块/大块覆盖时，归并为 covered_by_parent。

    这里必须是方向无关的：如果用户把两个 PDF 输入顺序对调，同样应该能把
    ``missing_in_right`` 或 ``extra_in_right`` 中的落单块，在对侧附近大块里找
    到可见文本覆盖证据。不能把扫描件、最终版、右侧写死。
    """
    pairs = ctx.pairs
    left_clauses = ctx.left_clauses
    right_clauses = ctx.right_clauses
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
        if is_local_repeated_no(orphan.clause_no or "") and not _has_explicit_parent_context(orphan):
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
            match_confidence=min(0.85, score_to_confidence(best_score)),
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
            match_confidence=min(0.85, score_to_confidence(best_score)),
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
    ctx.pairs = new_pairs
    ctx.round_stats["child_parent_cover"] = stats

def _repair_structure_titles(ctx: MatchContext) -> None:
    """纯结构标题未被右侧独立切出时，归并到右侧后续子条款。"""
    pairs = ctx.pairs
    right_clauses = ctx.right_clauses
    left_map = ctx.left_map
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
    ctx.pairs = new_pairs
    ctx.round_stats["structure_title"] = stats

def _repair_unmatched_contained_by_matched(ctx: MatchContext) -> None:
    """
    修复落单条款已被对侧已匹配长块覆盖的情况。

    与 _repair_covered_by_parent 不同，这里不要求明确父子编号关系，专门处理
    OCR/文本切分粒度不同造成的短标题、续段、局部条款落单。
    """
    pairs = ctx.pairs
    left_map = ctx.left_map
    right_map = ctx.right_map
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
                match_confidence=min(0.85, score_to_confidence(best_score)),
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
                match_confidence=min(0.85, score_to_confidence(best_score)),
                need_human_review=True,
            )
            _record("extra_right_contained_by_left", child, best_parent, ep, best_score, best_reason)

    new_pairs = [pair_map.get(p.pair_id, p) for p in pairs]
    if stats["covered_count"]:
        logger.info(
            f"长块覆盖修复: {stats['covered_count']} 条 "
            f"(missing={stats['missing_covered']} extra={stats['extra_covered']})"
        )
    ctx.pairs = new_pairs
    ctx.round_stats["contained_by_matched"] = stats

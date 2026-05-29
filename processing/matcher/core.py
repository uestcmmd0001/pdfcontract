from __future__ import annotations
"""块级匹配 — 将左侧条款块与右侧条款块配对。

P1 增强：
- 重复 clause_no 候选选择逻辑（目录条目防错配）
- 弱编号上下文约束（P1A-3）
- block_role 保护（appendix_toc vs appendix_body）
"""

import logging

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.matcher.context import MatchContext, combined_diagnostics, log_match_summary
from pmod.processing.matcher.rounds import run_match_rounds
from pmod.processing.matcher.repairs.registry import repair_rounds

logger = logging.getLogger("pdf_compare")

_MATCH_THRESHOLD = 0.65
_HIGH_CONFIDENCE_THRESHOLD = 0.85

from pmod.processing.matcher.scoring import (
    clause_identity_key,
    is_local_repeated_no,
    score_pair_detailed,
    score_to_confidence,
)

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
    ctx = MatchContext(
        left_clauses=left_clauses,
        right_clauses=right_clauses,
        match_threshold=match_threshold,
        high_confidence_threshold=high_confidence_threshold,
    )
    pairs = ctx.pairs
    matched_right_keys: set[tuple] = set()
    context_stats = ctx.context_stats

    def _right_key(clause: ClauseBlock) -> tuple:
        return clause_identity_key(clause)

    # 第一轮：为每个左侧条款找最佳右侧匹配
    for lc in left_clauses:
        best_rc: ClauseBlock | None = None
        best_score = 0.0
        best_type = "text"
        best_breakdown: dict = {}

        for rc in right_clauses:
            if _right_key(rc) in matched_right_keys:
                continue
            score, mtype, breakdown = score_pair_detailed(lc, rc, context_stats)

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
                if is_local_repeated_no(lc_no) or is_local_repeated_no(rc_no):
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
            match_conf = score_to_confidence(best_score)
            pairs.append(MatchedPair(
                pair_id=ctx.next_pair_id(),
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
                if is_local_repeated_no(lc_no) and best_breakdown.get("context_reason") == "weak_context_downgraded":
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
                pair_id=ctx.next_pair_id(),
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
                pair_id=ctx.next_pair_id(),
                left_clause_id=None,
                right_clause_id=rc.clause_id,
                match_type="extra_in_right",
                match_score=0.0,
                match_confidence=0.0,
                need_human_review=True,
            ))

    run_match_rounds(ctx, repair_rounds())

    combined_diag = combined_diagnostics(ctx)
    log_match_summary(ctx)
    return ctx.pairs, combined_diag

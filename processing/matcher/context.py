from __future__ import annotations

"""Shared context and diagnostics helpers for clause matching."""

import logging
from dataclasses import dataclass, field

from pmod.models.schemas import ClauseBlock, MatchedPair

logger = logging.getLogger("pdf_compare")

LEGACY_ROUND_STAT_KEYS = {
    "merge": "__merge_stats__",
    "weak_local": "__weak_local_stats__",
    "appendix_local": "__appendix_local_stats__",
    "covered_by_parent": "__covered_by_parent_stats__",
    "local_same_no": "__local_same_no_stats__",
    "contained_by_matched": "__contained_by_matched_stats__",
    "child_parent_cover": "__child_parent_cover_stats__",
    "structure_title": "__structure_title_stats__",
    "mirror_repair": "__mirror_repair_stats__",
    "duplicate_unmatched": "__duplicate_unmatched_stats__",
    "matched_duplicate": "__matched_duplicate_stats__",
    "attachment_issue": "__attachment_issue_stats__",
}


@dataclass
class MatchContext:
    # Clauses are treated as read-only for the lifetime of one matcher run; maps
    # and indexes below are built once from this immutable view.
    left_clauses: list[ClauseBlock]
    right_clauses: list[ClauseBlock]
    match_threshold: float
    high_confidence_threshold: float
    pairs: list[MatchedPair] = field(default_factory=list)
    resolution_examples: list[dict] = field(default_factory=list)
    context_stats: dict = field(default_factory=dict)
    round_stats: dict[str, dict] = field(default_factory=dict)
    pair_counter: int = 0
    left_map: dict[str, ClauseBlock] = field(init=False)
    right_map: dict[str, ClauseBlock] = field(init=False)
    left_no_index: dict[str, list[ClauseBlock]] = field(init=False)

    def __post_init__(self) -> None:
        if not self.context_stats:
            self.context_stats = make_context_stats()
        self.left_map = {clause.clause_id: clause for clause in self.left_clauses}
        self.right_map = {clause.clause_id: clause for clause in self.right_clauses}
        self.left_no_index = self._build_left_no_index()

    def next_pair_id(self) -> str:
        self.pair_counter += 1
        return f"pair_{self.pair_counter:03d}"

    def get_left(self, clause_id: str | None) -> ClauseBlock | None:
        return self.left_map.get(clause_id or "")

    def get_right(self, clause_id: str | None) -> ClauseBlock | None:
        return self.right_map.get(clause_id or "")

    def _build_left_no_index(self) -> dict[str, list[ClauseBlock]]:
        index: dict[str, list[ClauseBlock]] = {}
        for clause in self.left_clauses:
            no = (clause.clause_no or "").strip()
            if no:
                index.setdefault(no, []).append(clause)
        return index


def make_context_stats() -> dict:
    return {
        "candidate_checked": 0,
        "candidate_boosted": 0,
        "candidate_downgraded": 0,
        "candidate_role_mismatch": 0,
        "final_boosted": 0,
        "final_downgraded": 0,
        "final_role_mismatch": 0,
        "rejected": 0,
        "examples": [],
        "rejected_examples": [],
        "role_mismatch_examples": [],
    }


def combined_diagnostics(ctx: MatchContext) -> list[dict]:
    diagnostics = list(ctx.resolution_examples)
    diagnostics.append({"__context_stats__": ctx.context_stats})
    for key, stats in ctx.round_stats.items():
        diagnostics.append({LEGACY_ROUND_STAT_KEYS.get(key, key): stats})
    return diagnostics


def log_match_summary(ctx: MatchContext) -> None:
    pairs = ctx.pairs
    round_stats = ctx.round_stats
    merge_stats = round_stats.get("merge", {})
    weak_local_stats = round_stats.get("weak_local", {})
    appendix_local_stats = round_stats.get("appendix_local", {})
    covered_stats = round_stats.get("covered_by_parent", {})
    local_same_no_stats = round_stats.get("local_same_no", {})
    contained_stats = round_stats.get("contained_by_matched", {})
    child_parent_stats = round_stats.get("child_parent_cover", {})
    structure_title_stats = round_stats.get("structure_title", {})
    mirror_stats = round_stats.get("mirror_repair", {})
    duplicate_unmatched_stats = round_stats.get("duplicate_unmatched", {})
    matched_duplicate_stats = round_stats.get("matched_duplicate", {})
    attachment_issue_stats = round_stats.get("attachment_issue", {})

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

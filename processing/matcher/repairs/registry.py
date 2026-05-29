from __future__ import annotations

"""Post-match repair-round registry for clause matching."""

from pmod.processing.matcher.rounds import MatchRound
from pmod.processing.matcher.repairs.attachment import _repair_attachment_parse_issue_pairs
from pmod.processing.matcher.repairs.dedup import (
    _repair_duplicate_unmatched_against_matched,
    _repair_duplicate_unmatched_blocks,
)
from pmod.processing.matcher.repairs.duplicates import _resolve_duplicate_candidates
from pmod.processing.matcher.repairs.hierarchy import (
    _merge_parent_children,
    _repair_covered_by_parent,
    _repair_left_child_covered_by_right_block,
    _repair_structure_titles,
    _repair_unmatched_contained_by_matched,
    _repair_unmatched_mirrors,
)
from pmod.processing.matcher.repairs.local import (
    _match_appendix_locally,
    _match_weak_locally,
    _repair_local_same_no_unmatched,
)

def repair_rounds() -> list[MatchRound]:
    return [
        MatchRound("duplicate_candidates", _resolve_duplicate_candidates),
        MatchRound("parent_children", _merge_parent_children),
        MatchRound("weak_local", _match_weak_locally),
        MatchRound("appendix_local", _match_appendix_locally),
        MatchRound("covered_by_parent", _repair_covered_by_parent),
        MatchRound("local_same_no", _repair_local_same_no_unmatched),
        MatchRound("contained_by_matched", _repair_unmatched_contained_by_matched),
        MatchRound("child_parent_cover", _repair_left_child_covered_by_right_block),
        MatchRound("structure_titles", _repair_structure_titles),
        MatchRound("unmatched_mirrors", _repair_unmatched_mirrors),
        MatchRound("duplicate_unmatched", _repair_duplicate_unmatched_blocks),
        MatchRound("matched_duplicate", _repair_duplicate_unmatched_against_matched),
        MatchRound("attachment_issue", _repair_attachment_parse_issue_pairs),
    ]

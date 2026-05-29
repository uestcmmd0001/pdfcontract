from __future__ import annotations

"""Repair-round orchestration for matcher post-processing."""

from dataclasses import dataclass
from typing import Callable

from pmod.processing.matcher.context import MatchContext


@dataclass(frozen=True)
class MatchRound:
    name: str
    run: Callable[[MatchContext], None]


def run_match_rounds(ctx: MatchContext, rounds: list[MatchRound]) -> None:
    for round_item in rounds:
        round_item.run(ctx)

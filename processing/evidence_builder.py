from __future__ import annotations
"""证据层 — 字段抽取，供 LLM 参考，不直接下结论。"""

import re
import logging
from typing import Optional

from pmod.models.schemas import ClauseBlock, EvidenceItem, MatchedPair
from pmod.utils.text_utils import (
    extract_amounts, extract_dates, extract_percentages, extract_contract_numbers,
)

logger = logging.getLogger("pdf_compare")

# 主体名称关键词
_PARTY_PATTERNS = [
    r'(?:甲方|发包人|委托方|买方)[：:]\s*([^\n，,。]{2,30})',
    r'(?:乙方|承包人|受托方|卖方)[：:]\s*([^\n，,。]{2,30})',
]


def build_field_evidence(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
) -> dict[str, list[EvidenceItem]]:
    """
    对每个匹配对抽取字段证据。

    Returns:
        pair_id -> EvidenceItem 列表
    """
    result: dict[str, list[EvidenceItem]] = {}

    for pair in pairs:
        if pair.match_type in (
            "missing_in_right", "extra_in_right",
            "covered_by_parent", "repaired_unmatched_pair", "appendix_local_match",
        ):
            result[pair.pair_id] = []
            continue

        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        if not lc or not rc:
            result[pair.pair_id] = []
            continue

        evidence = []
        evidence.extend(_extract_amounts(lc.text, rc.text))
        evidence.extend(_extract_dates(lc.text, rc.text))
        evidence.extend(_extract_percentages(lc.text, rc.text))
        evidence.extend(_extract_contract_numbers(lc.text, rc.text))
        evidence.extend(_extract_parties(lc.text, rc.text))

        result[pair.pair_id] = evidence

    return result


def _extract_amounts(left_text: str, right_text: str) -> list[EvidenceItem]:
    l_vals = extract_amounts(left_text)
    r_vals = extract_amounts(right_text)
    if not l_vals and not r_vals:
        return []

    l_str = "、".join(l_vals) if l_vals else "（未找到）"
    r_str = "、".join(r_vals) if r_vals else "（未找到）"

    # 只有值不同时才生成证据
    if set(l_vals) == set(r_vals):
        return []

    return [EvidenceItem(
        field="amount",
        left_value=l_str,
        right_value=r_str,
        context="合同金额字段",
        confidence=0.85,
        reason=None,
    )]


def _extract_dates(left_text: str, right_text: str) -> list[EvidenceItem]:
    l_vals = extract_dates(left_text)
    r_vals = extract_dates(right_text)
    if not l_vals and not r_vals:
        return []
    if set(l_vals) == set(r_vals):
        return []

    return [EvidenceItem(
        field="date",
        left_value="、".join(l_vals) if l_vals else "（未找到）",
        right_value="、".join(r_vals) if r_vals else "（未找到）",
        context="日期字段",
        confidence=0.85,
        reason=None,
    )]


def _extract_percentages(left_text: str, right_text: str) -> list[EvidenceItem]:
    l_vals = extract_percentages(left_text)
    r_vals = extract_percentages(right_text)
    if not l_vals and not r_vals:
        return []
    if set(l_vals) == set(r_vals):
        return []

    return [EvidenceItem(
        field="percentage",
        left_value="、".join(l_vals) if l_vals else "（未找到）",
        right_value="、".join(r_vals) if r_vals else "（未找到）",
        context="百分比/税率字段",
        confidence=0.80,
        reason=None,
    )]


def _extract_contract_numbers(left_text: str, right_text: str) -> list[EvidenceItem]:
    l_vals = extract_contract_numbers(left_text)
    r_vals = extract_contract_numbers(right_text)
    if not l_vals and not r_vals:
        return []
    if set(l_vals) == set(r_vals):
        return []

    return [EvidenceItem(
        field="contract_no",
        left_value="、".join(l_vals) if l_vals else "（未找到）",
        right_value="、".join(r_vals) if r_vals else "（未找到）",
        context="合同编号上下文关键词后提取",
        confidence=0.90,
        reason=None,
    )]


def _extract_parties(left_text: str, right_text: str) -> list[EvidenceItem]:
    items = []
    for pattern in _PARTY_PATTERNS:
        l_matches = re.findall(pattern, left_text)
        r_matches = re.findall(pattern, right_text)
        if not l_matches and not r_matches:
            continue
        if set(l_matches) == set(r_matches):
            continue
        items.append(EvidenceItem(
            field="party",
            left_value="、".join(l_matches) if l_matches else "（未找到）",
            right_value="、".join(r_matches) if r_matches else "（未找到）",
            context="甲方/乙方字段",
            confidence=0.75,
            reason=None,
        ))
    return items

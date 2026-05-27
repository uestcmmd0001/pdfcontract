from __future__ import annotations
"""Detect OCR prefix truncation before semantic judging."""

from dataclasses import dataclass
import logging
import re
from typing import Optional

from pmod.models.schemas import ClauseBlock, EvidenceItem, MatchedPair
from pmod.utils.text_utils import normalize_for_compare

logger = logging.getLogger("pdf_compare")

_NATURAL_ENDINGS = ("。", "；", ";", ".", "）", ")", "！", "？")
_UNFINISHED_SUFFIXES = ("对", "合同", "按照", "包括", "如下", "及", "和", "或", "向", "在", "为", "按", "与")
_KEY_FIELD_MARKERS = (
    "amount", "date", "ratio", "period", "rate", "percentage", "contract_no",
    "金额", "日期", "比例", "期限", "税率", "百分比", "合同编号",
)


@dataclass
class TruncationFlag:
    pair_id: str
    suspected: bool
    short_side: str
    reason: str
    short_len: int
    long_len: int
    length_ratio: float
    prefix_probe_len: int
    prefix_consistent: bool
    ends_unnaturally: bool
    short_is_ocr: bool
    long_is_reliable: bool
    same_clause_or_high_confidence: bool
    has_key_field_conflict: bool
    relation: str
    short_text_preview: str
    long_text_preview: str


def detect_truncations(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
) -> dict[str, TruncationFlag]:
    """Return pair-level flags for likely OCR prefix truncation."""
    flags: dict[str, TruncationFlag] = {}
    for pair in pairs:
        flag = _detect_pair(pair, left_map, right_map, evidence_map.get(pair.pair_id, []))
        if flag and flag.suspected:
            flags[pair.pair_id] = flag

    if flags:
        logger.info(f"OCR截断疑似检测: {len(flags)} 对")
    return flags


def _detect_pair(
    pair: MatchedPair,
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence: list[EvidenceItem],
) -> Optional[TruncationFlag]:
    if pair.match_type in ("missing_in_right", "extra_in_right", "attachment_parse_issue_pair"):
        return None
    lc = left_map.get(pair.left_clause_id or "")
    rc = right_map.get(pair.right_clause_id or "")
    if not lc or not rc:
        return None

    l_text = lc.text or ""
    r_text = rc.text or ""
    l_norm = normalize_for_compare(l_text)
    r_norm = normalize_for_compare(r_text)
    if len(l_norm) == len(r_norm):
        return None

    if len(l_norm) <= len(r_norm):
        short_clause, long_clause = lc, rc
        short_text, long_text = l_text, r_text
        short_norm, long_norm = l_norm, r_norm
        short_side = "left"
    else:
        short_clause, long_clause = rc, lc
        short_text, long_text = r_text, l_text
        short_norm, long_norm = r_norm, l_norm
        short_side = "right"

    short_len = len(short_norm)
    long_len = len(long_norm)
    if short_len < 30 or long_len < 45:
        return None

    length_ratio = short_len / long_len if long_len else 1.0

    same_or_high = _same_clause_no(lc, rc) or (pair.match_confidence or 0) >= 0.85
    short_is_ocr = _is_ocr_clause(short_clause)
    long_is_reliable = _is_reliable_long_side(long_clause, long_text)
    ends_unnatural = _ends_unnaturally(short_text)
    key_conflict = _has_key_field_conflict(evidence)
    unfinished_suffix = _has_unfinished_suffix(short_text)
    relation, prefix_consistent, prefix_probe_len = _visible_relation(short_norm, long_norm)
    if not prefix_consistent:
        body_relation, body_consistent, body_probe_len = _visible_relation(
            _strip_clause_heading(short_norm),
            _strip_clause_heading(long_norm),
        )
        if body_consistent:
            relation, prefix_consistent, prefix_probe_len = body_relation, body_consistent, body_probe_len
    missing_tail_len = long_len - short_len
    natural_tail_gap = prefix_consistent and _has_meaningful_missing_tail(short_norm, long_norm)
    length_gap_ok = (
        length_ratio < 0.72
        or (unfinished_suffix and missing_tail_len >= 5)
        or (prefix_consistent and ends_unnatural and missing_tail_len >= 6 and length_ratio < 0.90)
        or (prefix_consistent and missing_tail_len >= 15 and length_ratio < 0.88)
        or natural_tail_gap
    )

    suspected = all((
        same_or_high,
        prefix_consistent,
        ends_unnatural or natural_tail_gap,
        length_gap_ok,
        long_is_reliable,
        not key_conflict,
    ))
    if not suspected and prefix_consistent and not key_conflict and (
        same_or_high or _safe_visible_fragment_candidate(pair, lc, rc, relation)
    ):
        suspected = _looks_like_visible_fragment(
            short_clause=short_clause,
            short_norm=short_norm,
            long_norm=long_norm,
            relation=relation,
            missing_len=missing_tail_len,
            ends_unnatural=ends_unnatural,
        )
    if not suspected:
        return None

    return TruncationFlag(
        pair_id=pair.pair_id,
        suspected=True,
        short_side=short_side,
        reason="ocr_prefix_truncated",
        short_len=short_len,
        long_len=long_len,
        length_ratio=round(length_ratio, 4),
        prefix_probe_len=prefix_probe_len,
        prefix_consistent=prefix_consistent,
        ends_unnaturally=ends_unnatural,
        short_is_ocr=short_is_ocr,
        long_is_reliable=long_is_reliable,
        same_clause_or_high_confidence=same_or_high,
        has_key_field_conflict=key_conflict,
        relation=relation,
        short_text_preview=(short_text or "")[:120],
        long_text_preview=(long_text or "")[:120],
    )


def _same_clause_no(left: ClauseBlock, right: ClauseBlock) -> bool:
    l_no = _canonical_no(left.clause_no or "")
    r_no = _canonical_no(right.clause_no or "")
    return bool(l_no and r_no and l_no == r_no)


def _canonical_no(no: str) -> str:
    return (no or "").strip().replace("（", "(").replace("）", ")").rstrip("、．. ")


def _is_ocr_clause(clause: ClauseBlock) -> bool:
    source_blocks = getattr(clause, "source_blocks", []) or []
    return any("_ocr_" in bid or "_scl_" in bid for bid in source_blocks)


def _is_reliable_long_side(clause: ClauseBlock, text: str) -> bool:
    if not _is_ocr_clause(clause):
        return True
    return _ends_naturally(text)


def _ends_naturally(text: str) -> bool:
    t = (text or "").strip()
    return bool(t and t.endswith(_NATURAL_ENDINGS))


def _ends_unnaturally(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(_NATURAL_ENDINGS):
        return False
    return True


def _has_unfinished_suffix(text: str) -> bool:
    t = (text or "").strip()
    return bool(t and any(t.endswith(suffix) for suffix in _UNFINISHED_SUFFIXES))


def _prefix_consistent(short_norm: str, long_norm: str) -> tuple[bool, int]:
    if not short_norm or not long_norm:
        return False, 0
    # Try progressively shorter probes; OCR/text extraction often differs around spaces,
    # brackets, or the last few characters near the truncation point.
    for trim in (5, 10, 15, 20, 30):
        probe_len = max(20, len(short_norm) - trim)
        probe = short_norm[:probe_len]
        if long_norm.startswith(probe):
            return True, probe_len
        compact_probe = "".join(probe.split())
        compact_long = "".join(long_norm.split())
        if len(compact_probe) >= 20 and compact_long.startswith(compact_probe):
            return True, probe_len
    return False, max(20, len(short_norm) - 5)


def _visible_relation(short_norm: str, long_norm: str) -> tuple[str, bool, int]:
    prefix, probe_len = _prefix_consistent(short_norm, long_norm)
    if prefix:
        return "prefix", True, probe_len

    if not short_norm or not long_norm:
        return "none", False, 0
    compact_short = "".join(short_norm.split())
    compact_long = "".join(long_norm.split())
    if len(compact_short) < 20:
        return "none", False, 0

    for trim in (0, 5, 10, 20):
        probe_len = max(20, len(compact_short) - trim)
        probe = compact_short[:probe_len]
        idx = compact_long.find(probe)
        if idx < 0:
            continue
        if idx <= 5:
            return "prefix", True, probe_len
        if compact_long.endswith(compact_short[-probe_len:]):
            return "suffix", True, probe_len
        return "middle", True, probe_len
    return "none", False, max(20, len(compact_short) - 5)


def _strip_clause_heading(norm_text: str) -> str:
    text = norm_text or ""
    text = re.sub(
        r"^(?:第[一二三四五六七八九十百]+条|附件[一二三四五六七八九十\d-]+|"
        r"\d{1,3}(?:\.\d{1,3})*|[（(]?\d{1,3}[）)]?|[一二三四五六七八九十]+)"
        r"[.、:：\s]*",
        "",
        text,
    )
    return text


def _looks_like_visible_fragment(
    short_clause: ClauseBlock,
    short_norm: str,
    long_norm: str,
    relation: str,
    missing_len: int,
    ends_unnatural: bool,
) -> bool:
    if len(short_norm) < 30 or len(long_norm) < 45:
        return False
    if relation in ("suffix", "middle") and missing_len >= 20:
        return True
    if relation == "prefix" and (ends_unnatural or missing_len >= 12):
        return True
    # Text PDFs can be split by block_builder even when not OCR; this catches
    # visible half-clauses such as "36.3 ... 发包人可按".
    source_blocks = getattr(short_clause, "source_blocks", []) or []
    if any("_ocr_" in bid or "_scl_" in bid for bid in source_blocks):
        return False
    return relation in ("prefix", "suffix", "middle") and missing_len >= 12


def _safe_visible_fragment_candidate(
    pair: MatchedPair,
    left: ClauseBlock,
    right: ClauseBlock,
    relation: str,
) -> bool:
    if relation not in ("prefix", "suffix", "middle"):
        return False
    if (pair.match_confidence or 0) < 0.70:
        return False
    if abs((left.page_start or 0) - (right.page_start or 0)) > 1:
        return False
    return _is_ocr_clause(left) or _is_ocr_clause(right)


def _has_meaningful_missing_tail(short_norm: str, long_norm: str) -> bool:
    if not short_norm or not long_norm:
        return False
    if not long_norm.startswith(short_norm):
        compact_short = "".join(short_norm.split())
        compact_long = "".join(long_norm.split())
        if not compact_long.startswith(compact_short):
            return False
        tail = compact_long[len(compact_short):]
    else:
        tail = long_norm[len(short_norm):]
    tail = tail.strip()
    return len(tail) >= 18


def _has_key_field_conflict(evidence: list[EvidenceItem]) -> bool:
    for item in evidence:
        field = item.field or ""
        if not any(marker in field for marker in _KEY_FIELD_MARKERS):
            continue
        left_value = item.left_value or ""
        right_value = item.right_value or ""
        if left_value and right_value and left_value != right_value:
            return True
    return False

from __future__ import annotations

"""Parse anomaly rematch stage.

This is a unified pre-processing step that classifies pairs the matcher
already produced into structured rematch_status outcomes, before evidence
extraction and LLM judging see them. Step 1 only handles attachment /
title-only OCR loss — the most unambiguous category. Other categories
(low_confidence, evidence_subset, etc.) keep going through their existing
repairer paths until this stage covers them too.

Status values (mirrors the design proposed in earlier discussions):

- verified_same_parse_anomaly  : 双侧扩展后内容一致，确认是解析边界差异，不是合同差异
- likely_same_needs_review     : 疑似一致但证据不足，建议人工复核
- real_text_difference         : 双侧扩展后仍是真差异，保持 confirmed_diff
- unresolved_parse_anomaly     : 解析明显异常但无法自动判定（如附件 OCR 整段丢失）
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from pmod.models.schemas import ClauseBlock, MatchedPair


REMATCH_STATUS_VERIFIED_SAME = "verified_same_parse_anomaly"
REMATCH_STATUS_LIKELY_SAME = "likely_same_needs_review"
REMATCH_STATUS_REAL_DIFF = "real_text_difference"
REMATCH_STATUS_UNRESOLVED = "unresolved_parse_anomaly"


_SIGNATURE_KEYWORDS = (
    "盖章", "签章", "发包人：", "承包人：", "发包人:", "承包人:",
    "法定代表人", "授权代表",
)
_ATTACHMENT_PREFIXES = ("附件", "附表")
_HIGH_SENSITIVITY_FIELDS = {
    "amount", "date", "percentage", "contract_no", "party", "period", "rate"
}
_MISSING_MARKERS = {"", "（未找到）", "(未找到)", "未找到", "none", "null", "nan"}


@dataclass
class RematchResult:
    pair_id: str
    rematch_status: str
    category: str
    reason: str
    short_side: str
    long_side: str
    short_clause_id: Optional[str]
    long_clause_id: Optional[str]
    short_length: int
    long_length: int
    length_ratio: float
    nearby_failure_pages: list[int] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def run_parse_anomaly_rematch(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: Optional[dict[str, list]] = None,
    parse_issues: Optional[list[dict]] = None,
) -> dict[str, RematchResult]:
    """Step 1 entry point. Only attachment-title-only category is detected here."""
    results: dict[str, RematchResult] = {}
    for pair in pairs:
        result = _detect_attachment_title_only(
            pair=pair,
            left_map=left_map,
            right_map=right_map,
            evidence_map=evidence_map or {},
            parse_issues=parse_issues or [],
        )
        if result:
            results[pair.pair_id] = result
    return results


def rematch_results_to_dict(
    results: dict[str, RematchResult],
) -> dict[str, dict[str, Any]]:
    return {pair_id: asdict(result) for pair_id, result in results.items()}


def get_rematch_status(result: Any) -> str:
    if not result:
        return ""
    if hasattr(result, "rematch_status"):
        return getattr(result, "rematch_status", "") or ""
    if isinstance(result, dict):
        return result.get("rematch_status") or ""
    return ""


def _detect_attachment_title_only(
    *,
    pair: MatchedPair,
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list],
    parse_issues: list[dict],
) -> Optional[RematchResult]:
    if pair.match_type not in ("covered_by_parent", "repaired_unmatched_pair"):
        return None
    if not pair.left_clause_id or not pair.right_clause_id:
        return None

    lc = left_map.get(pair.left_clause_id)
    rc = right_map.get(pair.right_clause_id)
    if not lc or not rc:
        return None

    left_text = (lc.text or "").strip()
    right_text = (rc.text or "").strip()
    left_len = len(left_text)
    right_len = len(right_text)
    if left_len == 0 or right_len == 0:
        return None

    if right_len <= left_len:
        short_side, long_side = "right", "left"
        short_clause, long_clause = rc, lc
        short_text, long_text = right_text, left_text
        short_len, long_len = right_len, left_len
    else:
        short_side, long_side = "left", "right"
        short_clause, long_clause = lc, rc
        short_text, long_text = left_text, right_text
        short_len, long_len = left_len, right_len

    if long_len < 100:
        return None

    ratio = short_len / max(long_len, 1)
    if ratio >= 0.20:
        return None

    if not _is_ocr_clause(short_clause):
        return None

    if not _is_attachment_title_or_signature_only(short_clause, long_clause):
        return None

    if _has_high_sensitivity_field_conflict(evidence_map.get(pair.pair_id) or []):
        return None

    nearby_failure_pages = _nearby_failure_pages(
        side=short_side,
        page=short_clause.page_start or 0,
        parse_issues=parse_issues,
    )

    details = {
        "short_clause_no": getattr(short_clause, "clause_no", None),
        "long_clause_no": getattr(long_clause, "clause_no", None),
        "short_block_role": getattr(short_clause, "block_role", None),
        "long_block_role": getattr(long_clause, "block_role", None),
        "short_text_preview": short_text[:120],
        "long_text_preview": long_text[:200],
        "match_type": pair.match_type,
        "match_confidence": pair.match_confidence,
    }

    return RematchResult(
        pair_id=pair.pair_id,
        rematch_status=REMATCH_STATUS_UNRESOLVED,
        category="attachment_title_only",
        reason=(
            f"{short_side}侧附件/表格相关条款仅识别到标题、附表名或签署信息，"
            f"长度仅{short_len}字，对侧长度{long_len}字（比例{ratio:.2f}），"
            "疑似该侧扫描页OCR大段漏识，无法判定为真实合同差异。"
        ),
        short_side=short_side,
        long_side=long_side,
        short_clause_id=getattr(short_clause, "clause_id", None),
        long_clause_id=getattr(long_clause, "clause_id", None),
        short_length=short_len,
        long_length=long_len,
        length_ratio=round(ratio, 4),
        nearby_failure_pages=nearby_failure_pages,
        details=details,
    )


def _is_ocr_clause(clause: ClauseBlock) -> bool:
    source_blocks = list(getattr(clause, "source_blocks", []) or [])
    cid = getattr(clause, "clause_id", "") or ""
    source_blocks.append(cid)
    return any(
        ("_ocr_" in bid) or ("_scl_" in bid)
        for bid in source_blocks if bid
    )


def _is_attachment_title_or_signature_only(
    short_clause: ClauseBlock,
    long_clause: ClauseBlock,
) -> bool:
    """Short clause must look like attachment title / signature stub.

    The long clause must indicate we are inside an attachment/table region —
    either by clause_no, block_role, clause_path, or text prefix. This keeps
    us out of normal-body N:1 split cases (which are already handled by the
    covered-parent aligned-groups suppression).
    """
    if not _looks_attachment_or_table_context(long_clause):
        return False

    short_text = (short_clause.text or "").strip()
    if not short_text:
        return False

    no = (getattr(short_clause, "clause_no", None) or "").strip()
    title = (getattr(short_clause, "title", None) or "").strip()
    role = (getattr(short_clause, "block_role", None) or "").strip()

    if role in ("signature", "appendix_toc"):
        return True

    if any(no.startswith(prefix) for prefix in _ATTACHMENT_PREFIXES):
        return True
    if any(short_text.startswith(prefix) for prefix in _ATTACHMENT_PREFIXES):
        return True
    if title and any(title.startswith(prefix) for prefix in _ATTACHMENT_PREFIXES):
        return True

    if _is_signature_only_text(short_text):
        return True

    # 短侧仅是引用附件/附表的简短开场句（如 "43. 本安全生产管理协议书作为合同附件,
    # 与合同具有同等效力."），自身长度极短但对侧承载完整附表正文。
    if len(short_text) <= 80 and any(
        prefix in short_text for prefix in _ATTACHMENT_PREFIXES + ("协议书",)
    ):
        return True

    return False


def _looks_attachment_or_table_context(clause: ClauseBlock) -> bool:
    no = (getattr(clause, "clause_no", None) or "").strip()
    role = (getattr(clause, "block_role", None) or "").strip()
    path = getattr(clause, "clause_path", []) or []
    text = (clause.text or "").strip()

    if role in ("table", "appendix_body", "appendix_toc"):
        return True
    if any(no.startswith(prefix) for prefix in _ATTACHMENT_PREFIXES):
        return True
    if any(str(item).startswith("附件") for item in path):
        return True
    if any(prefix in text[:80] for prefix in _ATTACHMENT_PREFIXES):
        return True
    return False


def _is_signature_only_text(text: str) -> bool:
    if not text:
        return False
    hits = sum(1 for kw in _SIGNATURE_KEYWORDS if kw in text)
    return hits >= 2


def _has_high_sensitivity_field_conflict(evidence_items: list) -> bool:
    for item in evidence_items or []:
        field = _evidence_field(item)
        if field not in _HIGH_SENSITIVITY_FIELDS:
            continue
        left_value = _evidence_value(item, "left_value")
        right_value = _evidence_value(item, "right_value")
        if _is_missing_value(left_value) or _is_missing_value(right_value):
            continue
        if left_value and right_value and left_value != right_value:
            return True
    return False


def _evidence_field(item) -> str:
    if hasattr(item, "field"):
        return getattr(item, "field", "") or ""
    if isinstance(item, dict):
        return item.get("field") or ""
    return ""


def _evidence_value(item, name: str) -> str:
    if hasattr(item, name):
        return getattr(item, name, "") or ""
    if isinstance(item, dict):
        return item.get(name) or ""
    return ""


def _is_missing_value(value: str) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized in _MISSING_MARKERS


def _nearby_failure_pages(
    *,
    side: str,
    page: int,
    parse_issues: list[dict],
    window: int = 10,
) -> list[int]:
    pages: set[int] = set()
    for issue in parse_issues or []:
        if issue.get("side") != side:
            continue
        reason = str(issue.get("reason") or "")
        if not reason.startswith("ocr_failed"):
            continue
        issue_page = int(issue.get("page") or 0)
        if not issue_page:
            continue
        if abs(issue_page - page) <= window:
            pages.add(issue_page)
    return sorted(pages)

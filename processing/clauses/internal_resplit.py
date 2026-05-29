from __future__ import annotations

"""Split clauses that contain multiple same-level clause numbers.

OCR fallback can merge adjacent numbered clauses into one ClauseBlock, for
example "(11) ...\n(12) ...". This pass keeps the matcher input closer to the
contract structure by splitting only obvious same-level, sequential headings.
"""

import logging
import re
from dataclasses import replace
from typing import Optional

from pmod.models.schemas import ClauseBlock
from pmod.utils.text_utils import detect_clause_no

logger = logging.getLogger("pdf_compare")

_LINE_HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:"
    r"[（(]\d{1,3}[）)]"
    r"|\d{1,3}[、．.](?!\d)"
    r"|\d{1,3}\.\d{1,3}(?:\.\d{1,3})?"
    r"|第[一二三四五六七八九十百\d]+条"
    r"|附件[一二三四五六七八九十\d]+"
    r")"
)


def resplit_internal_clause_numbers(
    clauses: list[ClauseBlock],
) -> tuple[list[ClauseBlock], list[dict]]:
    """Split clauses whose text contains sequential same-level headings."""
    if not clauses:
        return clauses, []

    result: list[ClauseBlock] = []
    examples: list[dict] = []

    for clause in clauses:
        split_clauses = _resplit_one(clause)
        result.extend(split_clauses)
        if len(split_clauses) > 1:
            examples.append({
                "source_file": clause.source_file,
                "original_clause_id": clause.clause_id,
                "original_clause_no": clause.clause_no,
                "page_start": clause.page_start,
                "page_end": clause.page_end,
                "split_count": len(split_clauses),
                "split_clause_ids": [c.clause_id for c in split_clauses],
                "split_clause_nos": [c.clause_no for c in split_clauses],
                "text_preview": (clause.text or "")[:160],
            })

    if examples:
        logger.info(f"条款内部编号二次切分: {len(examples)} 个合并块 -> {len(result)} 个条款块")

    return result, examples


def _resplit_one(clause: ClauseBlock) -> list[ClauseBlock]:
    text = clause.text or ""
    clause_no = clause.clause_no or ""
    if not text.strip() or not clause_no.strip():
        return [clause]

    headings = _find_same_level_headings(text, clause_no)
    if len(headings) <= 1:
        return [clause]

    segments: list[tuple[str, str]] = []
    for idx, (start, no) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        segment_text = text[start:end].strip()
        if segment_text:
            segments.append((no, segment_text))

    if len(segments) <= 1:
        return [clause]

    return [_make_split_clause(clause, idx, no, segment_text) for idx, (no, segment_text) in enumerate(segments)]


def _find_same_level_headings(text: str, clause_no: str) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    for match in _LINE_HEADING_RE.finditer(text):
        line = text[match.start(): text.find("\n", match.start()) if "\n" in text[match.start():] else len(text)]
        detected = detect_clause_no(line.strip())
        if detected:
            matches.append((match.start(), detected))

    if len(matches) <= 1:
        return []

    first_pos, first_no = matches[0]
    if first_pos > 3:
        return []
    if _canonical_no(first_no) != _canonical_no(clause_no):
        return []

    accepted = [matches[0]]
    prev_no = first_no
    for pos, no in matches[1:]:
        if not _is_next_same_level(prev_no, no):
            break
        accepted.append((pos, no))
        prev_no = no

    return accepted if len(accepted) > 1 else []


def _make_split_clause(
    original: ClauseBlock,
    idx: int,
    clause_no: str,
    text: str,
) -> ClauseBlock:
    title = text.splitlines()[0].strip() if text.strip() else original.title
    clause_id = original.clause_id if idx == 0 else f"{original.clause_id}__resplit_{idx + 1:02d}"
    clause_path = _replace_path_tail(original.clause_path or [], original.clause_no or "", clause_no)

    return replace(
        original,
        clause_id=clause_id,
        clause_no=clause_no,
        title=title,
        text=text,
        clause_path=clause_path,
        anchor_type="strong" if clause_no else original.anchor_type,
    )


def _replace_path_tail(path: list[str], old_no: str, new_no: str) -> list[str]:
    if not path:
        return [new_no] if new_no else []
    if _canonical_no(path[-1]) == _canonical_no(old_no):
        return path[:-1] + [new_no]
    if new_no and _canonical_no(path[-1]) != _canonical_no(new_no):
        return path + [new_no]
    return path[:]


def _is_next_same_level(left: str, right: str) -> bool:
    left_key = _number_key(left)
    right_key = _number_key(right)
    if not left_key or not right_key:
        return False
    if left_key[0] != right_key[0]:
        return False

    kind = left_key[0]
    left_value = left_key[1]
    right_value = right_key[1]

    if kind in {"paren", "arabic", "article", "appendix"}:
        return isinstance(left_value, int) and right_value == left_value + 1

    if kind == "decimal":
        left_parts = left_value
        right_parts = right_value
        return (
            isinstance(left_parts, tuple)
            and isinstance(right_parts, tuple)
            and len(left_parts) == len(right_parts)
            and left_parts[:-1] == right_parts[:-1]
            and right_parts[-1] == left_parts[-1] + 1
        )

    return False


def _number_key(no: str) -> Optional[tuple[str, object]]:
    normalized = _canonical_no(no)

    m = re.fullmatch(r"\((\d{1,3})\)", normalized)
    if m:
        return "paren", int(m.group(1))

    m = re.fullmatch(r"(\d{1,3})[、.]", normalized)
    if m:
        return "arabic", int(m.group(1))

    m = re.fullmatch(r"(\d{1,3}(?:\.\d{1,3})+)", normalized)
    if m:
        return "decimal", tuple(int(part) for part in normalized.split("."))

    m = re.fullmatch(r"第([一二三四五六七八九十百\d]+)条", normalized)
    if m:
        value = _cn_or_int(m.group(1))
        return ("article", value) if value is not None else None

    m = re.fullmatch(r"附件([一二三四五六七八九十\d]+)", normalized)
    if m:
        value = _cn_or_int(m.group(1))
        return ("appendix", value) if value is not None else None

    return None


def _canonical_no(no: str) -> str:
    return (
        (no or "")
        .strip()
        .replace("（", "(")
        .replace("）", ")")
        .replace("．", ".")
        .rstrip(" ")
    )


def _cn_or_int(value: str) -> Optional[int]:
    if value.isdigit():
        return int(value)

    digits = {
        "零": 0,
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if value == "十":
        return 10
    if value.startswith("十") and len(value) == 2:
        return 10 + digits.get(value[1], 0)
    if value.endswith("十") and len(value) == 2:
        return digits.get(value[0], 0) * 10
    if "十" in value and len(value) == 3:
        left, right = value.split("十", 1)
        return digits.get(left, 0) * 10 + digits.get(right, 0)
    if len(value) == 1:
        return digits.get(value)
    return None

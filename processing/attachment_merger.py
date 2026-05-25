from __future__ import annotations
"""附件跨页表格合并。

目标：
把同一附件编号的连续表格页合并成一个 ClauseBlock，避免同一附件被 OCR 拆成多条
extra/missing。
"""

import logging
import re
from typing import Optional

from pmod.models.schemas import ClauseBlock

logger = logging.getLogger("pdf_compare")

_ATTACHMENT_NO_RE = re.compile(r"^附件[一二三四五六七八九十\d]+$")


def _normalize_attachment_no(clause_no: str) -> Optional[str]:
    no = (clause_no or "").strip()
    if not no:
        return None
    no = no.replace("（", "(").replace("）", ")").rstrip("、．. :：")
    m = re.match(r"^附件([一二三四五六七八九十\d]+)", no)
    if not m:
        return None
    return f"附件{m.group(1)}"


def _normalize_title(title: str) -> str:
    return re.sub(r"\s+", "", (title or "").strip())


def _is_attachment_table(clause: ClauseBlock) -> bool:
    role = getattr(clause, "block_role", None) or "unknown"
    if role != "table":
        return False
    return _normalize_attachment_no(clause.clause_no or "") is not None


def _merge_group(clauses: list[ClauseBlock]) -> ClauseBlock:
    clauses = sorted(clauses, key=lambda c: (c.page_start, c.clause_id))
    first = clauses[0]
    merged_text_parts = []
    seen_texts = set()
    for c in clauses:
        text = (c.text or "").strip()
        if not text:
            continue
        normalized = re.sub(r"\s+", "", text)
        if normalized in seen_texts:
            continue
        seen_texts.add(normalized)
        merged_text_parts.append(text)

    merged_text = "\n".join(merged_text_parts)
    return ClauseBlock(
        clause_id=first.clause_id,
        source_file=first.source_file,
        clause_no=first.clause_no,
        title=first.title,
        text=merged_text,
        source_blocks=[bid for c in clauses for bid in c.source_blocks],
        page_start=min(c.page_start for c in clauses),
        page_end=max(c.page_end for c in clauses),
        bbox_list=[bbox for c in clauses for bbox in c.bbox_list],
        anchor_type=first.anchor_type,
        confidence=min(c.confidence or 0.8 for c in clauses),
        parent_no=first.parent_no,
        clause_path=first.clause_path,
        block_role=first.block_role,
    )


def merge_attachment_tables(clauses: list[ClauseBlock]) -> tuple[list[ClauseBlock], list[dict]]:
    """
    合并连续的附件表格页。

    只合并：
    - block_role == table
    - clause_no 形如 附件6 / 附件1
    - 同一 source_file
    - 同一附件编号
    - 同一标题（去空白后）
    - 页码连续或近连续（差值 <= 1）
    """
    if not clauses:
        return clauses, []

    result: list[ClauseBlock] = []
    merged_examples: list[dict] = []

    group: list[ClauseBlock] = []
    group_key: tuple[str, str, str] | None = None
    last_page = None

    def _flush() -> None:
        nonlocal group, group_key, last_page
        if not group:
            return
        if len(group) == 1:
            result.append(group[0])
        else:
            merged = _merge_group(group)
            result.append(merged)
            merged_examples.append({
                "source_file": merged.source_file,
                "clause_no": merged.clause_no,
                "title": merged.title,
                "merged_clause_id": merged.clause_id,
                "merged_pages": [c.page_start for c in group],
                "merged_count": len(group),
                "absorbed_clause_ids": [c.clause_id for c in group[1:]],
                "page_start": merged.page_start,
                "page_end": merged.page_end,
                "text_preview": (merged.text or "")[:120],
            })
        group = []
        group_key = None
        last_page = None

    for clause in clauses:
        if not _is_attachment_table(clause):
            _flush()
            result.append(clause)
            continue

        att_no = _normalize_attachment_no(clause.clause_no or "")
        title_key = _normalize_title(clause.title or "")
        key = (clause.source_file, att_no or "", title_key)
        page = clause.page_start or 0

        if not group:
            group = [clause]
            group_key = key
            last_page = page
            continue

        if key == group_key and last_page is not None and page <= last_page + 1:
            group.append(clause)
            last_page = page
            continue

        _flush()
        group = [clause]
        group_key = key
        last_page = page

    _flush()

    if merged_examples:
        logger.info(f"附件表格合并: {len(merged_examples)} 组")
    return result, merged_examples

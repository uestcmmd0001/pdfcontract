from __future__ import annotations
"""条款块生成 — DocumentBlock 列表 -> ClauseBlock 列表。"""

import re
import logging
from typing import Optional

from pmod.models.schemas import ClauseBlock, DocumentBlock
from pmod.processing.clauses.anchor_detector import detect_anchor_type
from pmod.utils.text_utils import (
    detect_clause_no,
    infer_parent_no,
    build_clause_path,
    infer_block_role,
    update_context_stack,
)

logger = logging.getLogger("pdf_compare")

_MAX_TITLE_LEN = 80


def _is_clause_header(text: str) -> bool:
    t = text.strip()
    if len(t) > _MAX_TITLE_LEN:
        return False
    return detect_clause_no(t) is not None


def build_clause_blocks(blocks: list[DocumentBlock]) -> list[ClauseBlock]:
    """
    将 DocumentBlock 列表切分为 ClauseBlock 列表。

    策略：
    1. 遇到条款标题行（强锚点），开启新条款。
    2. 后续正文块合并到当前条款。
    3. 如果没有识别到任何条款标题，将所有块合并为一个条款。
    4. 同时维护层级上下文栈，填充 parent_no / clause_path / block_role。
    """
    if not blocks:
        return []

    source_file = blocks[0].source_file
    clauses: list[ClauseBlock] = []
    clause_counter = 0

    current_blocks: list[DocumentBlock] = []
    current_title: Optional[str] = None
    current_clause_no: Optional[str] = None

    # 层级上下文栈：记录当前所在的路径节点
    context_stack: list[str] = []

    def _flush():
        nonlocal clause_counter, current_blocks, current_title, current_clause_no, context_stack
        if not current_blocks:
            return
        clause_counter += 1
        clause_id = f"{source_file}_clause_{clause_counter:03d}"
        text = "\n".join(b.text for b in current_blocks if b.text.strip())

        page_start = next((b.page for b in current_blocks if b.page is not None), 0)
        page_end = next((b.page for b in reversed(current_blocks) if b.page is not None), 0)
        bbox_list = [b.bbox for b in current_blocks if b.bbox is not None]

        confidences = [b.confidence for b in current_blocks if b.confidence is not None]
        conf = min(confidences) if confidences else 0.5

        anchor_types = [detect_anchor_type(b.text) for b in current_blocks]
        if "strong" in anchor_types:
            anchor_type = "strong"
        elif "weak" in anchor_types:
            anchor_type = "weak"
        else:
            anchor_type = "none"

        # 层级信息
        parent_no = infer_parent_no(current_clause_no) if current_clause_no else None
        clause_path = build_clause_path(current_clause_no, context_stack[:-1] if context_stack and context_stack[-1] == current_clause_no else context_stack)
        block_role = infer_block_role(current_clause_no, current_title, text, context_stack)

        clauses.append(ClauseBlock(
            clause_id=clause_id,
            source_file=source_file,
            clause_no=current_clause_no,
            title=current_title,
            text=text,
            source_blocks=[b.block_id for b in current_blocks],
            page_start=page_start,
            page_end=page_end,
            bbox_list=bbox_list,
            anchor_type=anchor_type,
            confidence=round(conf, 4),
            parent_no=parent_no,
            clause_path=clause_path,
            block_role=block_role,
        ))
        current_blocks = []
        current_title = None
        current_clause_no = None

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue

        if _is_clause_header(text):
            _flush()
            current_title = text
            current_clause_no = detect_clause_no(text)
            current_blocks = [block]
            # 更新上下文栈
            if current_clause_no:
                context_stack = update_context_stack(context_stack, current_clause_no)
        else:
            current_blocks.append(block)

    _flush()

    # 没有识别到任何条款，把所有块合并为一个
    if not clauses and blocks:
        text = "\n".join(b.text for b in blocks if b.text.strip())
        page_start = next((b.page for b in blocks if b.page is not None), 0)
        page_end = next((b.page for b in reversed(blocks) if b.page is not None), 0)
        confidences = [b.confidence for b in blocks if b.confidence is not None]
        clauses.append(ClauseBlock(
            clause_id=f"{source_file}_clause_001",
            source_file=source_file,
            clause_no=None,
            title=None,
            text=text,
            source_blocks=[b.block_id for b in blocks],
            page_start=page_start,
            page_end=page_end,
            bbox_list=[b.bbox for b in blocks if b.bbox],
            anchor_type="none",
            confidence=round(min(confidences), 4) if confidences else 0.5,
            parent_no=None,
            clause_path=[],
            block_role="unknown",
        ))

    logger.info(f"条款块生成完成: {source_file} -> {len(clauses)} 个条款块")
    return clauses

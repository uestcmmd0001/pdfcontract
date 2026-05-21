from __future__ import annotations
"""文本归一化。"""

from pmod.models.schemas import DocumentBlock
from pmod.utils.text_utils import normalize_text


def normalize_blocks(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
    """对 DocumentBlock 列表做文本归一化，raw_text 保留原始，text 写归一化结果。"""
    for block in blocks:
        block.text = normalize_text(block.raw_text)
    return blocks

from __future__ import annotations
"""文本型 PDF 解析 — PyMuPDF 提取 text + bbox，计算 extraction_confidence。"""

import logging
import re
from pathlib import Path
from typing import Any

import fitz

from pmod.models.schemas import DocumentBlock
from pmod.utils.text_utils import detect_clause_no, is_noise_line

logger = logging.getLogger("pdf_compare")

# 文本质量 -> extraction_confidence 映射
_QUALITY_CONFIDENCE = {
    "good": 0.95,
    "weak": 0.65,
    "garbled": 0.30,
    "empty": 0.10,
}


def parse_pdf_text_pages(
    pdf_path: str | Path,
    page_info: list[dict],
    source_file: str,
) -> list[DocumentBlock]:
    """
    解析文本型 PDF 页面，返回 DocumentBlock 列表。

    Args:
        pdf_path: PDF 文件路径
        page_info: inspect_pdf_by_page 返回的 pages 列表
        source_file: "left" | "right"

    Returns:
        DocumentBlock 列表，只处理 recommended_parser == "pymupdf_text" 的页面
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    blocks: list[DocumentBlock] = []
    block_counter = 0

    # 建立页码 -> 质量信息的映射
    page_quality_map = {p["page"]: p for p in page_info}

    for page_no in range(1, len(doc) + 1):
        pinfo = page_quality_map.get(page_no, {})
        if pinfo.get("recommended_parser") != "pymupdf_text":
            logger.debug(f"跳过非文本页: {source_file} 第{page_no}页 ({pinfo.get('recommended_parser')})")
            continue

        quality = pinfo.get("text_quality", "weak")
        extraction_confidence = _QUALITY_CONFIDENCE.get(quality, 0.65)

        page = doc[page_no - 1]
        raw_blocks = page.get_text("blocks")
        # raw_blocks: (x0, y0, x1, y1, text, block_no, block_type)
        # block_type 0=text, 1=image
        text_blocks = [b for b in raw_blocks if b[6] == 0 and b[4].strip()]
        text_blocks.sort(key=lambda b: (b[1], b[0]))  # 按 y0, x0 排序

        for b in text_blocks:
            x0, y0, x1, y1, text, _, _ = b
            text = text.strip()
            if not text or is_noise_line(text):
                continue

            block_id = f"{source_file}_p{page_no:03d}_b{block_counter:04d}"
            block_counter += 1
            clause_no = detect_clause_no(text)

            # 判断块类型
            block_type = _detect_block_type(text)

            blocks.append(DocumentBlock(
                block_id=block_id,
                source_file=source_file,
                source_type="pdf_text",
                page=page_no,
                type=block_type,
                text=text,
                raw_text=text,
                bbox=[round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                bbox_source="pymupdf",
                confidence=extraction_confidence,
                text_quality=quality,
            ))

    doc.close()
    logger.info(f"文本解析完成: {source_file} {pdf_path.name} -> {len(blocks)} 个块")
    return blocks


def _detect_block_type(text: str) -> str:
    """简单判断块类型。"""
    t = text.strip()
    # 页眉页脚特征：很短且含页码
    if len(t) < 10 and re.search(r'\d', t):
        return "footer"
    # 标题特征：短文本且以条款编号开头
    if len(t) < 80 and detect_clause_no(t):
        return "title"
    return "paragraph"

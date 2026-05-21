from __future__ import annotations
"""PDF 渲染 — 将指定页面渲染为 PNG 图片，供 OCR 使用。"""

import logging
from pathlib import Path

import fitz

logger = logging.getLogger("pdf_compare")


def render_scanned_pages(
    pdf_path: str | Path,
    page_nos: list[int],          # 1-based 页码列表，只渲染这些页
    pages_dir: str | Path,
    dpi: int = 200,
    max_side: int = 2500,
    use_cache: bool = True,
) -> dict[int, Path]:
    """
    只渲染需要 OCR 的页面（扫描型页面），返回 page_no -> 图片路径 的映射。

    Args:
        pdf_path:   PDF 文件路径
        page_nos:   需要渲染的页码列表（1-based）
        pages_dir:  图片输出目录
        dpi:        渲染分辨率
        max_side:   图片最大边长（像素），超出则等比缩小
        use_cache:  图片已存在时跳过渲染

    Returns:
        {page_no: image_path} 字典
    """
    pages_dir = Path(pages_dir)
    pages_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    result: dict[int, Path] = {}

    for page_no in page_nos:
        img_path = pages_dir / f"page_{page_no:03d}.png"
        result[page_no] = img_path

        if use_cache and img_path.exists():
            logger.debug(f"页面图片已缓存，跳过渲染: {img_path.name}")
            continue

        if page_no < 1 or page_no > len(doc):
            logger.warning(f"页码越界，跳过渲染: page {page_no}")
            continue

        page = doc[page_no - 1]
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        w, h = pix.width, pix.height
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            mat2 = fitz.Matrix(zoom * scale, zoom * scale)
            pix = page.get_pixmap(matrix=mat2, alpha=False)

        pix.save(str(img_path))
        logger.info(f"渲染页面 {page_no}: {img_path.name} ({pix.width}x{pix.height})")

    doc.close()
    return result

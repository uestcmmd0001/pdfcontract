from __future__ import annotations
"""页级 PDF 文件识别 — 逐页判断文本型/扫描型/混合型。"""

import re
import logging
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger("pdf_compare")

# 合同常见关键词，用于判断文本质量
_CONTRACT_KEYWORDS = [
    '甲方', '乙方', '合同', '协议', '条款', '付款', '金额', '日期',
    '违约', '保修', '附件', '签字', '盖章', '履行', '终止',
]

# 乱码字符模式（非中文、非ASCII、非常用标点）
_GARBLED_RE = re.compile(r'[^一-鿿 -~　-〿＀-￯\n\r\t]')


def _calc_text_quality(text: str) -> dict[str, Any]:
    """计算页面文本质量指标。"""
    if not text or not text.strip():
        return {
            "text_length": 0,
            "cn_char_ratio": 0.0,
            "garbled_char_ratio": 0.0,
            "keyword_hit_count": 0,
            "text_quality": "empty",
        }

    total = len(text)
    cn_chars = len(re.findall(r'[一-鿿]', text))
    garbled = len(_GARBLED_RE.findall(text))
    keyword_hits = sum(1 for kw in _CONTRACT_KEYWORDS if kw in text)

    cn_ratio = cn_chars / total
    garbled_ratio = garbled / total

    # 判断质量
    if total < 20:
        quality = "empty"
    elif garbled_ratio > 0.15:
        quality = "garbled"
    elif cn_ratio < 0.05 and keyword_hits == 0:
        quality = "weak"
    elif keyword_hits >= 2 and cn_ratio >= 0.1:
        quality = "good"
    else:
        quality = "weak"

    return {
        "text_length": total,
        "cn_char_ratio": round(cn_ratio, 4),
        "garbled_char_ratio": round(garbled_ratio, 4),
        "keyword_hit_count": keyword_hits,
        "text_quality": quality,
    }


def inspect_pdf_by_page(
    pdf_path: str | Path,
    min_text_chars: int = 50,
) -> dict[str, Any]:
    """
    逐页识别 PDF 类型，返回页级检测结果。

    Returns:
        {
            "file_path": str,
            "page_count": int,
            "pdf_type": "text" | "scanned" | "mixed",
            "pages": [
                {
                    "page": int,           # 1-based
                    "text_extractable": bool,
                    "text_quality": str,   # good / weak / garbled / empty
                    "recommended_parser": str,  # pymupdf_text / ocr / vlm
                    "text_length": int,
                    "cn_char_ratio": float,
                    "garbled_char_ratio": float,
                    "keyword_hit_count": int,
                }
            ]
        }
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    page_count = len(doc)

    pages_info = []
    text_pages = 0
    scanned_pages = 0

    for page_no in range(1, page_count + 1):
        page = doc[page_no - 1]
        text = page.get_text("text")
        metrics = _calc_text_quality(text)

        quality = metrics["text_quality"]
        text_extractable = quality in ("good", "weak") and metrics["text_length"] >= min_text_chars

        if text_extractable and quality == "good":
            recommended_parser = "pymupdf_text"
            text_pages += 1
        elif text_extractable and quality == "weak":
            # 弱质量文本：P0 阶段仍走文本路线，但标记置信度低
            recommended_parser = "pymupdf_text"
            text_pages += 1
        else:
            recommended_parser = "ocr"
            scanned_pages += 1

        pages_info.append({
            "page": page_no,
            "text_extractable": text_extractable,
            "text_quality": quality,
            "recommended_parser": recommended_parser,
            "text_length": metrics["text_length"],
            "cn_char_ratio": metrics["cn_char_ratio"],
            "garbled_char_ratio": metrics["garbled_char_ratio"],
            "keyword_hit_count": metrics["keyword_hit_count"],
        })

    doc.close()

    if scanned_pages == 0:
        pdf_type = "text"
    elif text_pages == 0:
        pdf_type = "scanned"
    else:
        pdf_type = "mixed"

    logger.info(
        f"页级识别完成: {pdf_path.name} | {page_count}页 | "
        f"文本型={text_pages} 扫描型={scanned_pages} | pdf_type={pdf_type}"
    )

    return {
        "file_path": str(pdf_path),
        "page_count": page_count,
        "pdf_type": pdf_type,
        "pages": pages_info,
    }

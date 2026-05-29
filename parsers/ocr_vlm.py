from __future__ import annotations
"""OCR 模块 — 调用 Qwen3-VL 对扫描型 PDF 页面做 OCR，输出 DocumentBlock 列表。"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.llm.prompts import OCR_PROMPT_VERSION, OCR_SYSTEM_PROMPT, OCR_USER_PROMPT_TEMPLATE
from pmod.models.schemas import DocumentBlock
from pmod.processing.clauses.parse_issue_markers import format_ocr_failure_text
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import detect_clause_no, is_noise_line

logger = logging.getLogger("pdf_compare")

# OCR 失败时的 extraction_confidence
_OCR_FAILED_CONFIDENCE = 0.10
_OCR_SUCCESS_CONFIDENCE = 0.80   # OCR 成功但置信度低于文本提取


def ocr_single_page(
    image_path: Path,
    page_no: int,
    client: QwenClient,
    cache: FileCache,
    ocr_dir: Path,
) -> dict:
    """
    对单页图片做 OCR，返回结构化结果 dict。
    结果缓存到 ocr_dir，失败时返回降级结果不抛异常。
    """
    img_bytes = image_path.read_bytes()
    cache_key = FileCache.make_key(img_bytes.hex()[:64], OCR_PROMPT_VERSION, str(page_no))

    cached = cache.get(cache_key)
    if cached is not None:
        logger.debug(f"OCR 缓存命中: page {page_no}")
        return cached

    prompt = OCR_USER_PROMPT_TEMPLATE.format(page_no=page_no)

    try:
        raw = client.chat_image(
            prompt=prompt,
            image_path=image_path,
            system_prompt=OCR_SYSTEM_PROMPT,
            temperature=0,
        )
    except Exception as e:
        logger.error(f"OCR API 调用失败 page {page_no}: {e}")
        return _fallback(page_no, str(e))

    # 保存原始响应
    (ocr_dir / f"page_{page_no:03d}_raw.txt").write_text(raw, encoding="utf-8")

    parsed = extract_json_from_text(raw)
    if parsed is None:
        # 重试一次，加强 JSON 约束
        logger.warning(f"OCR JSON 解析失败 page {page_no}，重试")
        try:
            raw2 = client.chat_image(
                prompt=prompt + "\n\n注意：只输出 JSON，不要有任何其他文字。",
                image_path=image_path,
                system_prompt=OCR_SYSTEM_PROMPT,
                temperature=0,
            )
            parsed = extract_json_from_text(raw2)
        except Exception:
            pass

    if parsed is None:
        logger.error(f"OCR JSON 解析最终失败 page {page_no}")
        result = _fallback(page_no, "JSON解析失败")
    else:
        result = parsed
        if "page" not in result:
            result["page"] = page_no

    # 保存结构化结果
    (ocr_dir / f"page_{page_no:03d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cache.set(cache_key, result)
    logger.info(f"OCR 完成: page {page_no}, blocks={len(result.get('blocks', []))}")
    return result


def ocr_pages(
    image_map: dict[int, Path],   # page_no -> image_path
    client: QwenClient,
    cache: FileCache,
    ocr_dir: Path,
    source_file: str,
    max_workers: int = 4,
) -> list[DocumentBlock]:
    """
    并发 OCR 多页，返回 DocumentBlock 列表（按页码排序）。
    单页失败不影响整体流程。
    """
    ocr_dir.mkdir(parents=True, exist_ok=True)
    page_results: dict[int, dict] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(ocr_single_page, img_path, page_no, client, cache, ocr_dir): page_no
            for page_no, img_path in image_map.items()
        }
        for future in as_completed(futures):
            page_no = futures[future]
            try:
                page_results[page_no] = future.result()
            except Exception as e:
                logger.error(f"OCR 页面 {page_no} 异常: {e}")
                page_results[page_no] = _fallback(page_no, str(e))

    blocks: list[DocumentBlock] = []
    for page_no in sorted(page_results.keys()):
        blocks.extend(_result_to_blocks(page_results[page_no], page_no, source_file))

    return blocks


def ocr_pages_dry_run(
    page_nos: list[int],
    source_file: str,
) -> list[DocumentBlock]:
    """干跑模式下生成占位 OCR block，不调用 API。"""
    blocks = []
    for page_no in page_nos:
        block_id = f"{source_file}_ocr_p{page_no:03d}_dry"
        blocks.append(DocumentBlock(
            block_id=block_id,
            source_file=source_file,
            source_type="pdf_ocr",
            page=page_no,
            type="paragraph",
            text="[干跑模式：OCR 已跳过]",
            raw_text="[干跑模式：OCR 已跳过]",
            bbox=None,
            bbox_source="estimated",
            confidence=_OCR_FAILED_CONFIDENCE,
            text_quality="ocr_skipped",
        ))
    return blocks


def _result_to_blocks(result: dict, page_no: int, source_file: str) -> list[DocumentBlock]:
    """将单页 OCR 结果转换为 DocumentBlock 列表。"""
    blocks: list[DocumentBlock] = []
    block_idx = 0
    has_error = "error" in result

    for b in result.get("blocks", []):
        text = b.get("text", "").strip()
        if not text:
            continue

        btype = b.get("type", "paragraph")
        if btype in ("header_footer", "page_number"):
            continue
        if is_noise_line(text):
            continue

        block_id = f"{source_file}_ocr_p{page_no:03d}_b{block_idx:03d}"
        block_idx += 1

        uncertain = b.get("uncertain", False) or has_error
        confidence = _OCR_FAILED_CONFIDENCE if has_error else (
            0.60 if uncertain else _OCR_SUCCESS_CONFIDENCE
        )
        quality = "ocr_failed" if has_error else ("weak" if uncertain else "good")

        blocks.append(DocumentBlock(
            block_id=block_id,
            source_file=source_file,
            source_type="pdf_ocr",
            page=page_no,
            type=btype,
            text=text,
            raw_text=text,
            bbox=None,
            bbox_source="ocr",
            confidence=confidence,
            text_quality=quality,
        ))

    # 表格单元格
    for t_idx, table in enumerate(result.get("tables", [])):
        for r_idx, row in enumerate(table.get("rows", [])):
            for c_idx, cell_text in enumerate(row):
                cell_text = str(cell_text).strip()
                if not cell_text:
                    continue
                block_id = f"{source_file}_ocr_p{page_no:03d}_t{t_idx}_r{r_idx}_c{c_idx}"
                blocks.append(DocumentBlock(
                    block_id=block_id,
                    source_file=source_file,
                    source_type="pdf_ocr",
                    page=page_no,
                    type="table_cell",
                    text=cell_text,
                    raw_text=cell_text,
                    bbox=None,
                    bbox_source="ocr",
                    confidence=_OCR_SUCCESS_CONFIDENCE if not has_error else _OCR_FAILED_CONFIDENCE,
                    text_quality="ocr_failed" if has_error else "good",
                ))

    # OCR 失败时生成一个占位 block，保证页面有记录
    if not blocks:
        error_msg = result.get("error") or ""
        block_id = f"{source_file}_ocr_p{page_no:03d}_failed"
        failure_text = format_ocr_failure_text(error_msg)
        blocks.append(DocumentBlock(
            block_id=block_id,
            source_file=source_file,
            source_type="pdf_ocr",
            page=page_no,
            type="paragraph",
            text=failure_text,
            raw_text=failure_text,
            bbox=None,
            bbox_source="estimated",
            confidence=_OCR_FAILED_CONFIDENCE,
            text_quality="ocr_failed",
        ))

    return blocks


def _fallback(page_no: int, error_msg: str) -> dict:
    return {
        "page": page_no,
        "blocks": [],
        "tables": [],
        "error": error_msg,
    }

from __future__ import annotations

"""Mixed text/OCR PDF parsing orchestration."""

import logging
import os
from pathlib import Path

logger = logging.getLogger("pdf_compare")

def parse_pdf(
    pdf_path: str,
    page_info: dict,
    source_file: str,
    run_dir: Path,
    proc: dict,
    models: dict,
    dry_run: bool,
    ocr_cfg: dict | None = None,
) -> tuple:
    """
    混合型 PDF 解析。

    Returns:
        (text_blocks, ocr_clauses, ocr_diag)
        text_blocks:  文本型页面的 DocumentBlock 列表（后续走 block_builder）
        ocr_clauses:  扫描型页面结构化 OCR 直出的 ClauseBlock 列表（跳过 block_builder）
        ocr_diag:     OCR 诊断信息 dict
    """
    from pmod.parsers.pdf_text_parser import parse_pdf_text_pages
    from pmod.parsers.pdf_renderer import render_scanned_pages
    from pmod.utils.cache import FileCache

    ocr_cfg = ocr_cfg or {}
    use_structured = ocr_cfg.get("mode", "structured_with_fallback") == "structured_with_fallback"

    pages = page_info["pages"]
    text_pages = [p for p in pages if p["recommended_parser"] == "pymupdf_text"]
    ocr_page_nos = [p["page"] for p in pages if p["recommended_parser"] == "ocr"]

    text_blocks = []
    ocr_clauses = []
    ocr_diag: dict = {}

    # 文本型页面
    if text_pages:
        text_blocks = parse_pdf_text_pages(pdf_path, text_pages, source_file=source_file)
        logger.info(f"{source_file}: 文本提取 {len(text_pages)} 页 -> {len(text_blocks)} 个块")

    # 扫描型页面
    if ocr_page_nos:
        pages_dir = run_dir / "pages" / source_file
        ocr_dir = run_dir / "ocr" / source_file

        if dry_run:
            logger.info(f"{source_file}: 干跑模式，跳过 OCR ({len(ocr_page_nos)} 页)")
            from pmod.parsers.ocr_vlm import ocr_pages_dry_run
            dry_blocks = ocr_pages_dry_run(ocr_page_nos, source_file)
            # 干跑时退化为普通 blocks，不走结构化
            text_blocks.extend(dry_blocks)
            ocr_diag = {"total_pages": len(ocr_page_nos), "structured_success_pages": 0,
                        "fallback_pages": len(ocr_page_nos),
                        "fallback_reasons": {"dry_run": len(ocr_page_nos)},
                        "clauses_from_structured_ocr": 0, "clauses_from_fallback": 0}
        else:
            dpi = int(proc.get("render_dpi", 200))
            max_side = int(proc.get("max_image_side", 2500))
            use_cache = bool(proc.get("use_cache", True))
            image_map = render_scanned_pages(
                pdf_path, ocr_page_nos, pages_dir,
                dpi=dpi, max_side=max_side, use_cache=use_cache,
            )

            vl_cfg = models.get("qwen_vl", {})
            api_key = os.environ.get(vl_cfg.get("api_key_env", "QWEN_API_KEY"), "") or None
            from pmod.llm.qwen_client import QwenClient
            vl_client = QwenClient(
                endpoint=vl_cfg.get("endpoint", ""),
                model=vl_cfg.get("model", ""),
                api_key=api_key,
                timeout=180,
            )
            ocr_cache = FileCache(ocr_dir / "cache")
            max_workers = int(proc.get("ocr_concurrency", 4))

            if use_structured:
                from pmod.parsers.ocr_clause_qwen_vl import structured_ocr_pages
                ocr_clauses, ocr_diag = structured_ocr_pages(
                    image_map, vl_client, ocr_cache, ocr_dir,
                    source_file=source_file, max_workers=max_workers,
                    enable_structured=True,
                )
                logger.info(
                    f"{source_file}: 结构化OCR {len(ocr_page_nos)} 页 -> "
                    f"{len(ocr_clauses)} 个条款块 "
                    f"(结构化={ocr_diag.get('structured_success_pages',0)} "
                    f"fallback={ocr_diag.get('fallback_pages',0)})"
                )
            else:
                from pmod.parsers.ocr_vlm import ocr_pages
                ocr_blocks = ocr_pages(
                    image_map, vl_client, ocr_cache, ocr_dir,
                    source_file=source_file, max_workers=max_workers,
                )
                text_blocks.extend(ocr_blocks)
                ocr_diag = {"total_pages": len(ocr_page_nos), "structured_success_pages": 0,
                            "fallback_pages": len(ocr_page_nos),
                            "fallback_reasons": {"blocks_only": len(ocr_page_nos)},
                            "clauses_from_structured_ocr": 0,
                            "clauses_from_fallback": len(ocr_blocks)}
                logger.info(f"{source_file}: 普通OCR {len(ocr_page_nos)} 页 -> {len(ocr_blocks)} 个块")

    text_blocks.sort(key=lambda b: (b.page, b.block_id))
    return text_blocks, ocr_clauses, ocr_diag



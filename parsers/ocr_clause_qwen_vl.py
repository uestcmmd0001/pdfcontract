from __future__ import annotations
"""结构化条款 OCR — 让 VLM 直接按合同条款结构输出 ClauseBlock，跳过 block_builder。

双模式策略：
  1. structured_clause_ocr：VLM 直接输出条款结构，每个条款一个 ClauseBlock
  2. fallback：structured 失败时退回普通 OCR blocks，再走 block_builder

fallback 触发条件：
  - API 调用失败
  - JSON 解析失败
  - clauses 为空
  - 所有 clause 的 text 为空
  - 结构明显异常（clause 数量为 0 但页面文字较多）
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.llm.prompts import (
    STRUCTURED_CLAUSE_OCR_PROMPT_VERSION,
    STRUCTURED_CLAUSE_OCR_SYSTEM_PROMPT,
    STRUCTURED_CLAUSE_OCR_USER_PROMPT_TEMPLATE,
    OCR_PROMPT_VERSION,
    OCR_SYSTEM_PROMPT,
    OCR_USER_PROMPT_TEMPLATE,
)
from pmod.models.schemas import ClauseBlock, DocumentBlock
from pmod.processing.clauses.parse_issue_markers import format_ocr_failure_text
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import (
    detect_clause_no, is_noise_line,
    infer_parent_no, build_clause_path, infer_block_role, update_context_stack,
)

logger = logging.getLogger("pdf_compare")

_STRUCTURED_CONFIDENCE = 0.85
_FALLBACK_CONFIDENCE = 0.75
_FAILED_CONFIDENCE = 0.10
_TABLE_ROWS_MERGE_VERSION = "table_rows_v1"


# ── 单页结构化 OCR ────────────────────────────────────────────────────────────

def structured_ocr_single_page(
    image_path: Path,
    page_no: int,
    client: QwenClient,
    cache: FileCache,
    ocr_dir: Path,
) -> tuple[Optional[list[dict]], str]:
    """
    对单页做结构化条款 OCR。

    Returns:
        (clauses_list, mode)
        mode: "structured" | "fallback_api_error" | "fallback_json_error"
              | "fallback_empty" | "fallback_abnormal"
    """
    img_bytes = image_path.read_bytes()
    cache_key = FileCache.make_key(
        img_bytes.hex()[:64], STRUCTURED_CLAUSE_OCR_PROMPT_VERSION, str(page_no)
    )

    cached = cache.get(cache_key)
    if cached is not None:
        logger.debug(f"结构化OCR 缓存命中: page {page_no}")
        clauses = cached.get("clauses") or []
        tables = cached.get("tables")
        if tables is None:
            tables = _load_cached_structured_tables(ocr_dir, page_no)
        clauses = _merge_tables_into_structured_clauses(clauses, tables or [])
        return clauses, cached.get("mode", "structured")

    prompt = STRUCTURED_CLAUSE_OCR_USER_PROMPT_TEMPLATE.format(page_no=page_no)

    # 调用 VLM
    try:
        raw = client.chat_image(
            prompt=prompt,
            image_path=image_path,
            system_prompt=STRUCTURED_CLAUSE_OCR_SYSTEM_PROMPT,
            temperature=0,
        )
    except Exception as e:
        logger.warning(f"结构化OCR API 失败 page {page_no}: {e}")
        return None, "fallback_api_error"

    # 保存原始响应
    (ocr_dir / f"page_{page_no:03d}_structured_raw.txt").write_text(raw, encoding="utf-8")

    parsed = extract_json_from_text(raw)
    if parsed is None:
        # 重试一次
        try:
            raw2 = client.chat_image(
                prompt=prompt + "\n\n注意：只输出 JSON，不要有任何其他文字。",
                image_path=image_path,
                system_prompt=STRUCTURED_CLAUSE_OCR_SYSTEM_PROMPT,
                temperature=0,
            )
            parsed = extract_json_from_text(raw2)
        except Exception:
            pass

    if parsed is None:
        logger.warning(f"结构化OCR JSON 解析失败 page {page_no}")
        return None, "fallback_json_error"

    clauses = parsed.get("clauses", [])
    tables = parsed.get("tables", [])

    # 校验：clauses 为空
    if not clauses:
        logger.debug(f"结构化OCR 返回空 clauses page {page_no}，fallback")
        return None, "fallback_empty"

    # 校验：所有 clause text 为空
    valid = [c for c in clauses if (c.get("text") or "").strip()]
    if not valid:
        logger.debug(f"结构化OCR 所有 clause text 为空 page {page_no}，fallback")
        return None, "fallback_empty"

    # 校验：结构异常（只有1个clause但文本超长，可能是合并了多个）
    if len(valid) == 1 and len(valid[0].get("text", "")) > 800:
        logger.debug(f"结构化OCR 疑似条款合并 page {page_no}，fallback")
        return None, "fallback_abnormal"

    # 保存结构化结果
    clauses = _merge_tables_into_structured_clauses(clauses, tables)
    result = {
        "page": page_no,
        "clauses": clauses,
        "mode": "structured",
        "tables": tables,
        "table_rows_merge_version": _TABLE_ROWS_MERGE_VERSION,
    }
    (ocr_dir / f"page_{page_no:03d}_structured.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cache.set(cache_key, {
        "clauses": clauses,
        "tables": tables,
        "mode": "structured",
        "table_rows_merge_version": _TABLE_ROWS_MERGE_VERSION,
    })
    logger.info(f"结构化OCR 完成: page {page_no}, clauses={len(valid)}")
    return clauses, "structured"


def _load_cached_structured_tables(ocr_dir: Path, page_no: int) -> list:
    """旧缓存只存 clauses；从旁路结构化 JSON 补取 tables，避免整页重 OCR。"""
    path = ocr_dir / f"page_{page_no:03d}_structured.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    tables = data.get("tables")
    return tables if isinstance(tables, list) else []


def _merge_tables_into_structured_clauses(clauses: list[dict], tables: list) -> list[dict]:
    """把结构化 OCR 单独输出的表格行并入同页最合适的条款文本。"""
    if not clauses or not tables:
        return clauses or []

    table_chunks = _serialize_tables(tables)
    if not table_chunks:
        return clauses

    merged = [dict(c) for c in clauses]
    target_idx = _find_table_merge_target_clause(merged)
    if target_idx is None:
        return merged

    existing = str(merged[target_idx].get("text") or "").strip()
    existing_compact = _compact_text(existing)
    additions = [
        chunk for chunk in table_chunks
        if _compact_text(chunk) and _compact_text(chunk) not in existing_compact
    ]
    if not additions:
        return merged

    merged[target_idx]["text"] = "\n".join(part for part in [existing, *additions] if part).strip()
    if not merged[target_idx].get("type"):
        merged[target_idx]["type"] = "table"
    return merged


def _find_table_merge_target_clause(clauses: list[dict]) -> int | None:
    for idx in range(len(clauses) - 1, -1, -1):
        c = clauses[idx]
        ctype = str(c.get("type") or "").lower()
        no = str(c.get("clause_no") or "")
        title = str(c.get("title") or "")
        text = str(c.get("text") or "")
        probe = f"{no}\n{title}\n{text[:120]}"
        if ctype in ("table", "appendix"):
            return idx
        if any(marker in probe for marker in ("附件", "附表", "表", "清单", "处罚标准", "工程量")):
            return idx
    return len(clauses) - 1 if clauses else None


def _serialize_tables(tables: list) -> list[str]:
    chunks: list[str] = []
    for t_idx, table in enumerate(tables or [], start=1):
        rows = table.get("rows") if isinstance(table, dict) else None
        if not isinstance(rows, list):
            continue
        serialized_rows = []
        for row in rows:
            if not isinstance(row, list):
                row = [row]
            cells = [str(cell).strip() for cell in row if str(cell).strip()]
            if cells:
                serialized_rows.append(" | ".join(cells))
        if not serialized_rows:
            continue
        table_id = table.get("table_id") if isinstance(table, dict) else None
        label = str(table_id or f"table_{t_idx}")
        chunks.append("[OCR表格: " + label + "]\n" + "\n".join(serialized_rows))
    return chunks


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _validate_and_split_clause(
    raw_clause: dict,
    page_no: int,
    source_file: str,
    clause_counter: list,
    context_stack: list,   # 可变列表，函数内会更新
) -> list[ClauseBlock]:
    """
    校验单个 VLM 返回的 clause，做 mid-block split 和 clause_no 复核。
    返回一个或多个 ClauseBlock，同时更新 context_stack。
    """
    text = (raw_clause.get("text") or "").strip()
    if not text:
        return []

    vlm_clause_no = (raw_clause.get("clause_no") or "").strip() or None
    vlm_title = (raw_clause.get("title") or "").strip() or None
    continuation = bool(raw_clause.get("continuation", False))
    vlm_confidence = float(raw_clause.get("confidence", _STRUCTURED_CONFIDENCE))

    # 用 detect_clause_no 从 text 开头复核 clause_no
    detected_no = detect_clause_no(text)
    if vlm_clause_no and detected_no and vlm_clause_no != detected_no:
        logger.debug(f"clause_no 冲突: VLM={vlm_clause_no} detected={detected_no}")
        vlm_confidence = min(vlm_confidence, 0.65)
        clause_no = detected_no
    else:
        clause_no = vlm_clause_no or detected_no

    sub_clauses = _mid_block_split(text, page_no, source_file, clause_no, vlm_title,
                                   continuation, vlm_confidence, clause_counter,
                                   context_stack)
    return sub_clauses


def _mid_block_split(
    text: str,
    page_no: int,
    source_file: str,
    first_clause_no: Optional[str],
    first_title: Optional[str],
    continuation: bool,
    confidence: float,
    clause_counter: list,
    context_stack: list,   # 可变列表，函数内会更新
) -> list[ClauseBlock]:
    """
    对 text 做行级扫描，遇到新条款编号就切分。
    处理 VLM 把多个条款合并输出的情况。
    """
    lines = text.split("\n")
    segments: list[tuple[Optional[str], list[str]]] = []  # (clause_no, lines)
    current_no = first_clause_no
    current_lines: list[str] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            current_lines.append(line)
            continue

        # 第一行不重复检测（已经是 first_clause_no）
        if i == 0:
            current_lines.append(line)
            continue

        detected = detect_clause_no(stripped)
        if detected and detected != current_no:
            # 发现新条款编号，切分
            if current_lines:
                segments.append((current_no, current_lines))
            current_no = detected
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        segments.append((current_no, current_lines))

    result: list[ClauseBlock] = []
    for idx, (seg_no, seg_lines) in enumerate(segments):
        seg_text = "\n".join(seg_lines).strip()
        if not seg_text:
            continue

        clause_counter[0] += 1
        clause_id = f"{source_file}_scl_{clause_counter[0]:04d}"

        # 更新上下文栈
        if seg_no:
            context_stack[:] = update_context_stack(context_stack, seg_no)

        # 层级信息
        parent_no = infer_parent_no(seg_no) if seg_no else None
        seg_title = first_title if idx == 0 else detect_clause_no(seg_lines[0].strip())
        clause_path = build_clause_path(
            seg_no,
            context_stack[:-1] if context_stack and context_stack[-1] == seg_no else context_stack
        )
        block_role = infer_block_role(seg_no, seg_title, seg_text, context_stack)

        result.append(ClauseBlock(
            clause_id=clause_id,
            source_file=source_file,
            clause_no=seg_no,
            title=seg_title,
            text=seg_text,
            source_blocks=[f"{source_file}_ocr_p{page_no:03d}"],
            page_start=page_no,
            page_end=page_no,
            bbox_list=[],
            anchor_type="strong" if seg_no else "none",
            confidence=round(confidence if idx == 0 else confidence * 0.9, 4),
            parent_no=parent_no,
            clause_path=clause_path,
            block_role=block_role,
        ))

    return result


# ── continuation 合并 ─────────────────────────────────────────────────────────

def _merge_continuations(clauses: list[ClauseBlock]) -> list[ClauseBlock]:
    """将续文条款合并到前一个条款，保留层级信息。"""
    if not clauses:
        return clauses

    merged: list[ClauseBlock] = []
    for c in clauses:
        detected = detect_clause_no(c.text or "")
        if not detected and merged:
            prev = merged[-1]
            merged[-1] = ClauseBlock(
                clause_id=prev.clause_id,
                source_file=prev.source_file,
                clause_no=prev.clause_no,
                title=prev.title,
                text=prev.text + "\n" + c.text,
                source_blocks=prev.source_blocks + c.source_blocks,
                page_start=prev.page_start,
                page_end=c.page_end,
                bbox_list=prev.bbox_list + c.bbox_list,
                anchor_type=prev.anchor_type,
                confidence=min(prev.confidence or 0.8, c.confidence or 0.8),
                parent_no=prev.parent_no,
                clause_path=prev.clause_path,
                block_role=prev.block_role,
            )
        else:
            merged.append(c)
    return merged


# ── fallback 普通 OCR ─────────────────────────────────────────────────────────

def _fallback_ocr_single_page(
    image_path: Path,
    page_no: int,
    client: QwenClient,
    cache: FileCache,
    ocr_dir: Path,
) -> dict:
    """普通 OCR，返回 blocks dict。"""
    img_bytes = image_path.read_bytes()
    cache_key = FileCache.make_key(img_bytes.hex()[:64], OCR_PROMPT_VERSION, str(page_no))

    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    prompt = OCR_USER_PROMPT_TEMPLATE.format(page_no=page_no)
    try:
        raw = client.chat_image(
            prompt=prompt, image_path=image_path,
            system_prompt=OCR_SYSTEM_PROMPT, temperature=0,
        )
    except Exception as e:
        logger.error(f"普通OCR API 失败 page {page_no}: {e}")
        return {"page": page_no, "blocks": [], "tables": [], "error": str(e)}

    (ocr_dir / f"page_{page_no:03d}_raw.txt").write_text(raw, encoding="utf-8")
    parsed = extract_json_from_text(raw)
    if parsed is None:
        try:
            raw2 = client.chat_image(
                prompt=prompt + "\n\n注意：只输出 JSON，不要有任何其他文字。",
                image_path=image_path, system_prompt=OCR_SYSTEM_PROMPT, temperature=0,
            )
            parsed = extract_json_from_text(raw2)
        except Exception:
            pass

    result = parsed or {"page": page_no, "blocks": [], "tables": [], "error": "JSON解析失败"}
    if "page" not in result:
        result["page"] = page_no

    (ocr_dir / f"page_{page_no:03d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cache.set(cache_key, result)
    return result


def _fallback_blocks_to_clauses(
    result: dict,
    page_no: int,
    source_file: str,
    clause_counter: list,
) -> list[ClauseBlock]:
    """普通 OCR blocks -> ClauseBlock（复用 block_builder 逻辑）。"""
    from pmod.models.schemas import DocumentBlock
    from pmod.processing.clauses.block_builder import build_clause_blocks

    blocks: list[DocumentBlock] = []
    block_idx = 0
    has_error = "error" in result

    for b in result.get("blocks", []):
        text = (b.get("text") or "").strip()
        if not text or is_noise_line(text):
            continue
        btype = b.get("type", "paragraph")
        if btype in ("header_footer", "page_number"):
            continue
        block_id = f"{source_file}_ocr_p{page_no:03d}_b{block_idx:03d}"
        block_idx += 1
        conf = _FAILED_CONFIDENCE if has_error else (0.60 if b.get("uncertain") else _FALLBACK_CONFIDENCE)
        blocks.append(DocumentBlock(
            block_id=block_id, source_file=source_file, source_type="pdf_ocr",
            page=page_no, type=btype, text=text, raw_text=text,
            bbox=None, bbox_source="ocr",
            confidence=conf, text_quality="ocr_failed" if has_error else "good",
        ))

    for t_idx, table in enumerate(result.get("tables", []) or []):
        rows = table.get("rows") if isinstance(table, dict) else None
        if not isinstance(rows, list):
            continue
        row_lines = []
        for row in rows:
            if not isinstance(row, list):
                row = [row]
            cells = [str(cell).strip() for cell in row if str(cell).strip()]
            if cells:
                row_lines.append(" | ".join(cells))
        if not row_lines:
            continue
        block_id = f"{source_file}_ocr_p{page_no:03d}_t{t_idx:03d}"
        block_idx += 1
        text = "\n".join(row_lines)
        blocks.append(DocumentBlock(
            block_id=block_id, source_file=source_file, source_type="pdf_ocr",
            page=page_no, type="table", text=text, raw_text=text,
            bbox=None, bbox_source="ocr",
            confidence=_FAILED_CONFIDENCE if has_error else _FALLBACK_CONFIDENCE,
            text_quality="ocr_failed" if has_error else "good",
        ))

    if not blocks:
        block_id = f"{source_file}_ocr_p{page_no:03d}_failed"
        failure_text = format_ocr_failure_text(result.get("error") or "")
        blocks.append(DocumentBlock(
            block_id=block_id, source_file=source_file, source_type="pdf_ocr",
            page=page_no, type="paragraph",
            text=failure_text,
            raw_text=failure_text,
            bbox=None, bbox_source="estimated",
            confidence=_FAILED_CONFIDENCE, text_quality="ocr_failed",
        ))

    clauses = build_clause_blocks(blocks)
    # 更新 clause_counter
    clause_counter[0] += len(clauses)
    return clauses


# ── 主入口：并发处理所有扫描页 ───────────────────────────────────────────────

def structured_ocr_pages(
    image_map: dict[int, Path],
    client: QwenClient,
    cache: FileCache,
    ocr_dir: Path,
    source_file: str,
    max_workers: int = 4,
    enable_structured: bool = True,
) -> tuple[list[ClauseBlock], dict]:
    """
    并发处理所有扫描页，返回 (ClauseBlock列表, 诊断信息)。

    Args:
        enable_structured: True=优先结构化OCR，False=只用普通OCR blocks
    """
    ocr_dir.mkdir(parents=True, exist_ok=True)

    # 并发处理每页
    page_results: dict[int, tuple] = {}  # page_no -> (clauses_or_none, mode)

    def _process_page(page_no: int, img_path: Path):
        if enable_structured:
            clauses, mode = structured_ocr_single_page(img_path, page_no, client, cache, ocr_dir)
            if clauses is not None:
                return page_no, (clauses, mode)
            # fallback 到普通 OCR
            logger.info(f"page {page_no} fallback({mode}) -> 普通OCR")
            fallback_result = _fallback_ocr_single_page(img_path, page_no, client, cache, ocr_dir)
            return page_no, (fallback_result, mode)
        else:
            result = _fallback_ocr_single_page(img_path, page_no, client, cache, ocr_dir)
            return page_no, (result, "blocks_only")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_page, pno, img): pno
            for pno, img in image_map.items()
        }
        for future in as_completed(futures):
            pno = futures[future]
            try:
                pno, result = future.result()
                page_results[pno] = result
            except Exception as e:
                logger.error(f"页面 {pno} 处理异常: {e}")
                page_results[pno] = (None, f"exception:{e}")

    # 按页码顺序组装 ClauseBlock
    all_clauses: list[ClauseBlock] = []
    clause_counter = [0]
    # 跨页共享的上下文栈，保证跨页条款层级连续
    context_stack: list[str] = []

    diag = {
        "total_pages": len(image_map),
        "structured_success_pages": 0,
        "fallback_pages": 0,
        "fallback_reasons": {},
        "clauses_from_structured_ocr": 0,
        "clauses_from_fallback": 0,
    }

    for page_no in sorted(page_results.keys()):
        data, mode = page_results[page_no]

        if mode == "structured":
            page_clauses: list[ClauseBlock] = []
            for raw_c in (data or []):
                page_clauses.extend(
                    _validate_and_split_clause(raw_c, page_no, source_file, clause_counter, context_stack)
                )
            page_clauses = _merge_continuations(page_clauses)
            all_clauses.extend(page_clauses)
            diag["structured_success_pages"] += 1
            diag["clauses_from_structured_ocr"] += len(page_clauses)

        else:
            reason = mode if mode != "blocks_only" else "blocks_only"
            diag["fallback_reasons"][reason] = diag["fallback_reasons"].get(reason, 0) + 1
            diag["fallback_pages"] += 1

            if data is None:
                data = {"page": page_no, "blocks": [], "tables": [], "error": "no_data"}
            if isinstance(data, list):
                # 已经是 clauses（不应该发生，保险处理）
                all_clauses.extend(data)
            else:
                fb_clauses = _fallback_blocks_to_clauses(data, page_no, source_file, clause_counter)
                all_clauses.extend(fb_clauses)
                diag["clauses_from_fallback"] += len(fb_clauses)

    logger.info(
        f"{source_file} 结构化OCR: 成功={diag['structured_success_pages']} "
        f"fallback={diag['fallback_pages']} "
        f"条款总数={len(all_clauses)}"
    )
    return all_clauses, diag

from __future__ import annotations
"""Local visibility repair for unmatched presence pairs.

This module handles the case where one side has an unmatched clause
(`missing_in_right` / `extra_in_right`) but the counterpart may still be
visible in the other PDF image. It is intentionally side-agnostic: the
"orphan" can come from either left or right, and the target PDF is simply the
opposite side.
"""

from dataclasses import asdict, dataclass
import hashlib
import logging
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import normalize_for_compare, similarity

logger = logging.getLogger("pdf_compare")

ORPHAN_PRESENCE_PROMPT_VERSION = "orphan_presence_v1.0"

_SYSTEM_PROMPT = """你是合同扫描件局部核验助手。
你的任务是只读取图片中实际可见的文字，判断指定条款是否在图片中出现。
不能根据参考文本、另一份合同或常识补全文字；看不清就返回 unreadable。
忽略印章、签名、页眉页脚、页码和水印。只输出 JSON，不输出解释。"""

_USER_PROMPT_TEMPLATE = """请在图片中查找指定条款是否实际可见。

指定条款编号/标题：
{clause_label}

用于定位的参考文本（只用于定位，不可照抄补全）：
{orphan_text}

要求：
1. 只读取图片中实际可见的文字，不要猜测，不要根据参考文本补全。
2. 如果图片中可见该条款或其正文，status 输出 "found"，text 输出图片里实际可见的对应文字。
3. 如果图片中明确没有该条款，status 输出 "absent"。
4. 如果图片模糊、遮挡、裁切，无法确认是否存在，status 输出 "unreadable"。
5. 如果条款跨页，只输出图片中可见的相关文字。
6. 忽略印章、签名、页眉页脚、页码和水印。

输出严格 JSON：
{{
  "status": "found|absent|unreadable",
  "text": "只填写图片中实际可见的对应条款文字",
  "confidence": 0.0,
  "reason": "一句话说明判断依据"
}}"""


@dataclass
class OrphanPresenceRepairResult:
    pair_id: str
    orphan_side: str
    target_side: str
    status: str
    original_text: str
    found_text: str
    confidence: float
    pages: list[int]
    image_path: str
    reason: str
    consistency: str = "unknown"
    present_and_consistent: bool = False
    raw_response: str | None = None


def repair_orphan_presence(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    left_pdf_path: str | Path,
    right_pdf_path: str | Path,
    run_dir: str | Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int = 200,
    max_repairs: int = 0,
) -> dict[str, OrphanPresenceRepairResult]:
    """Verify remaining missing/extra pairs against the opposite PDF image."""
    candidates = [
        p for p in pairs
        if p.match_type in ("missing_in_right", "extra_in_right")
    ]
    if not candidates:
        return {}

    image_dir = Path(run_dir) / "orphan_presence_repair" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    left_pdf_path = Path(left_pdf_path)
    right_pdf_path = Path(right_pdf_path)

    results: dict[str, OrphanPresenceRepairResult] = {}
    processed = 0
    for pair in candidates:
        if max_repairs > 0 and processed >= max_repairs:
            break
        result = _repair_one(
            pair=pair,
            pairs=pairs,
            left_map=left_map,
            right_map=right_map,
            left_pdf_path=left_pdf_path,
            right_pdf_path=right_pdf_path,
            image_dir=image_dir,
            client=client,
            cache=cache,
            dpi=dpi,
        )
        if result:
            results[pair.pair_id] = result
            processed += 1

    if results:
        status_counts: dict[str, int] = {}
        consistent = 0
        for item in results.values():
            status_counts[item.status] = status_counts.get(item.status, 0) + 1
            if item.present_and_consistent:
                consistent += 1
        logger.info(
            "落单缺失/新增局部可见性核验: "
            f"{len(results)} 对，状态={status_counts}，可见且一致={consistent}"
        )
    return results


def repair_results_to_dict(results: dict[str, OrphanPresenceRepairResult]) -> dict[str, dict[str, Any]]:
    return {pair_id: asdict(result) for pair_id, result in results.items()}


def repair_status(result: Any) -> str:
    if not result:
        return ""
    if hasattr(result, "__dataclass_fields__"):
        return getattr(result, "status", "") or ""
    if isinstance(result, dict):
        return result.get("status") or ""
    return ""


def repair_is_present_and_consistent(result: Any) -> bool:
    if not result:
        return False
    if hasattr(result, "__dataclass_fields__"):
        return bool(getattr(result, "present_and_consistent", False))
    if isinstance(result, dict):
        return bool(result.get("present_and_consistent"))
    return False


def repair_issue_summary(result: Any) -> str:
    if hasattr(result, "__dataclass_fields__"):
        status = getattr(result, "status", "")
        side = getattr(result, "target_side", "")
        pages = getattr(result, "pages", []) or []
        reason = getattr(result, "reason", "") or ""
        image_path = getattr(result, "image_path", "") or ""
    elif isinstance(result, dict):
        status = result.get("status") or ""
        side = result.get("target_side") or ""
        pages = result.get("pages") or []
        reason = result.get("reason") or ""
        image_path = result.get("image_path") or ""
    else:
        return ""
    side_label = "左侧" if side == "left" else "右侧" if side == "right" else "对侧"
    page_text = "、".join(str(p) for p in pages) if pages else "未知"
    if status == "absent":
        return f"{side_label}第{page_text}页附近局部查找未发现对应条款。"
    return (
        f"{side_label}第{page_text}页附近已做局部可见性核验，"
        f"但无法可靠确认对应条款是否存在（状态={status}，原因={reason or '未说明'}）。"
        f"建议核查原PDF或局部截图：{image_path}"
    )


def _repair_one(
    pair: MatchedPair,
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    left_pdf_path: Path,
    right_pdf_path: Path,
    image_dir: Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int,
) -> OrphanPresenceRepairResult | None:
    orphan_side, target_side = _pair_sides(pair)
    if not orphan_side or not target_side:
        return None
    orphan = _orphan_clause(pair, left_map, right_map)
    if not orphan:
        return None

    target_pdf = right_pdf_path if target_side == "right" else left_pdf_path
    if not target_pdf.exists():
        logger.warning(f"落单局部核验跳过 {pair.pair_id}: PDF不存在 {target_pdf}")
        return None

    try:
        pages = _candidate_target_pages(
            pair=pair,
            orphan=orphan,
            pairs=pairs,
            left_map=left_map,
            right_map=right_map,
            target_side=target_side,
            target_pdf=target_pdf,
        )
        crop_path = _build_pages_crop(
            pdf_path=target_pdf,
            pages=pages,
            pair_id=pair.pair_id,
            target_side=target_side,
            image_dir=image_dir,
            dpi=dpi,
        )
    except Exception as exc:
        logger.warning(f"落单局部核验裁剪失败 {pair.pair_id}: {exc}")
        return OrphanPresenceRepairResult(
            pair_id=pair.pair_id,
            orphan_side=orphan_side,
            target_side=target_side,
            status="error",
            original_text=orphan.text or "",
            found_text="",
            confidence=0.0,
            pages=[],
            image_path="",
            reason=str(exc),
            consistency="not_applicable",
            present_and_consistent=False,
        )

    prompt = _USER_PROMPT_TEMPLATE.format(
        clause_label=(orphan.title or orphan.clause_no or "未知条款"),
        orphan_text=(orphan.text or "")[:700],
    )
    image_hash = _sha256_file(crop_path)
    cache_key = FileCache.make_key(
        ORPHAN_PRESENCE_PROMPT_VERSION,
        pair.pair_id,
        orphan_side,
        target_side,
        ",".join(str(p) for p in pages),
        image_hash,
        normalize_for_compare(orphan.text or "")[:300],
    )
    cached = cache.get(cache_key)
    raw_response = None
    if cached is None:
        try:
            raw_response = client.chat_image(
                prompt=prompt,
                image_path=crop_path,
                system_prompt=_SYSTEM_PROMPT,
                temperature=0,
            )
            parsed = extract_json_from_text(raw_response)
        except Exception as exc:
            logger.warning(f"落单局部核验VLM失败 {pair.pair_id}: {exc}")
            parsed = {
                "status": "error",
                "text": "",
                "confidence": 0.0,
                "reason": str(exc),
            }
        if not isinstance(parsed, dict):
            parsed = {
                "status": "error",
                "text": "",
                "confidence": 0.0,
                "reason": "VLM返回非JSON或无法解析",
            }
        cached = parsed
        cache.set(cache_key, {"parsed": parsed, "raw_response": raw_response})
    else:
        raw_response = cached.get("raw_response")
        cached = cached.get("parsed", cached)

    status = _normalize_status(cached.get("status"))
    found_text = str(cached.get("text") or "").strip()
    confidence = _safe_float(cached.get("confidence"), 0.0)
    reason = str(cached.get("reason") or "").strip()
    consistency, ok = _presence_consistency(orphan.text or "", found_text, status)
    return OrphanPresenceRepairResult(
        pair_id=pair.pair_id,
        orphan_side=orphan_side,
        target_side=target_side,
        status=status,
        original_text=orphan.text or "",
        found_text=found_text,
        confidence=confidence,
        pages=pages,
        image_path=str(crop_path),
        reason=reason,
        consistency=consistency,
        present_and_consistent=ok,
        raw_response=raw_response,
    )


def _pair_sides(pair: MatchedPair) -> tuple[str, str]:
    if pair.match_type == "missing_in_right":
        return "left", "right"
    if pair.match_type == "extra_in_right":
        return "right", "left"
    return "", ""


def _orphan_clause(
    pair: MatchedPair,
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
) -> ClauseBlock | None:
    if pair.match_type == "missing_in_right":
        return left_map.get(pair.left_clause_id or "")
    if pair.match_type == "extra_in_right":
        return right_map.get(pair.right_clause_id or "")
    return None


def _candidate_target_pages(
    pair: MatchedPair,
    orphan: ClauseBlock,
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    target_side: str,
    target_pdf: Path,
) -> list[int]:
    doc = fitz.open(str(target_pdf))
    try:
        page_count = len(doc)
    finally:
        doc.close()

    pages: set[int] = set()
    orphan_start = orphan.page_start or 1
    orphan_end = orphan.page_end or orphan_start

    # Same-page fallback remains useful when both PDFs have aligned pagination.
    for page in range(orphan_start - 1, orphan_end + 3):
        if 1 <= page <= page_count:
            pages.add(page)

    # Use matched anchors near the orphan on its own side to infer target pages.
    for matched in pairs:
        if matched.match_type in ("missing_in_right", "extra_in_right"):
            continue
        lc = left_map.get(matched.left_clause_id or "")
        rc = right_map.get(matched.right_clause_id or "")
        if not lc or not rc:
            continue
        source_clause = lc if orphan.source_file == "left" else rc
        target_clause = rc if target_side == "right" else lc
        if not source_clause or not target_clause:
            continue
        if not _near_source_orphan(orphan, source_clause):
            continue
        target_start = target_clause.page_start or 1
        target_end = target_clause.page_end or target_start
        for page in range(target_start - 1, target_end + 2):
            if 1 <= page <= page_count:
                pages.add(page)

    ordered = sorted(pages)
    if len(ordered) > 4:
        # Keep a small local window around the most likely pages.
        center = orphan_start
        ordered.sort(key=lambda p: (abs(p - center), p))
        ordered = sorted(ordered[:4])
    return ordered or [min(max(orphan_start, 1), page_count)]


def _near_source_orphan(orphan: ClauseBlock, source_clause: ClauseBlock) -> bool:
    orphan_start = orphan.page_start or 0
    source_start = source_clause.page_start or 0
    if orphan_start and source_start and abs(orphan_start - source_start) <= 2:
        return True
    orphan_path = getattr(orphan, "clause_path", []) or []
    source_path = getattr(source_clause, "clause_path", []) or []
    if orphan_path and source_path:
        return bool(set(orphan_path[:-1]) & set(source_path[:-1]))
    return False


def _build_pages_crop(
    pdf_path: Path,
    pages: list[int],
    pair_id: str,
    target_side: str,
    image_dir: Path,
    dpi: int,
) -> Path:
    image_dir.mkdir(parents=True, exist_ok=True)
    safe_pages = "_".join(str(p) for p in pages)
    out_path = image_dir / f"{pair_id}_{target_side}_pages_{safe_pages}.png"
    if out_path.exists():
        return out_path

    doc = fitz.open(str(pdf_path))
    try:
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        images = []
        for page_no in pages:
            page = doc[page_no - 1]
            rect = page.rect
            # Keep full page minus very small margins. Missing items can sit at
            # page top or bottom, so a fixed bottom/top crop is not enough.
            clip = fitz.Rect(
                rect.x0,
                rect.y0 + rect.height * 0.03,
                rect.x1,
                rect.y1 - rect.height * 0.03,
            )
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    finally:
        doc.close()

    width = max(img.width for img in images)
    height = sum(img.height for img in images)
    combined = Image.new("RGB", (width, height), "white")
    y = 0
    for img in images:
        combined.paste(img, (0, y))
        y += img.height
    combined.save(out_path)
    return out_path


def _presence_consistency(orphan_text: str, found_text: str, status: str) -> tuple[str, bool]:
    if status != "found" or not found_text:
        return "not_applicable", False

    orphan_norm = normalize_for_compare(orphan_text or "")
    found_norm = normalize_for_compare(found_text or "")
    if not orphan_norm or not found_norm:
        return "empty_text", False

    if orphan_norm in found_norm:
        return "orphan_text_contained_in_found", True
    if found_norm in orphan_norm and len(found_norm) >= 30:
        return "found_text_contained_in_orphan", True

    orphan_probe = _core_probe(orphan_norm)
    if orphan_probe and len(orphan_probe) >= 20 and orphan_probe in found_norm:
        return "orphan_core_probe_contained_in_found", True

    found_probe = _core_probe(found_norm)
    if found_probe and len(found_probe) >= 20 and found_probe in orphan_norm:
        return "found_core_probe_contained_in_orphan", True

    sim = similarity(orphan_norm[:500], found_norm[:500])
    if sim >= 0.86:
        return "high_similarity", True
    return "not_consistent", False


def _core_probe(norm_text: str) -> str:
    text = norm_text or ""
    import re

    text = re.sub(
        r"^(?:第[一二三四五六七八九十百]+条|附件[一二三四五六七八九十\d-]+|"
        r"\d{1,3}(?:\.\d{1,3})*|[（(]?\d{1,3}[）)]?|[一二三四五六七八九十]+)"
        r"[.、:：\s]*",
        "",
        text,
    )
    return text[:160]


def _normalize_status(status: Any) -> str:
    value = str(status or "").strip()
    allowed = {"found", "absent", "unreadable", "error"}
    return value if value in allowed else "unreadable"


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

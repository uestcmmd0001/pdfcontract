from __future__ import annotations
"""Local image verification for key-field subset mismatches.

This repair handles matched pairs where one side is OCR text and its extracted
key-field set is a strict subset of the other side. The goal is to verify the
original PDF image before treating the missing field as a real contract change.
"""

from dataclasses import asdict, dataclass
import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.models.schemas import ClauseBlock, EvidenceItem, MatchedPair
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import normalize_for_compare, similarity

logger = logging.getLogger("pdf_compare")

EVIDENCE_SUBSET_PROMPT_VERSION = "evidence_subset_v1.0"

_SYSTEM_PROMPT = """你是合同扫描件局部核验助手。
你的任务是只读取图片中实际可见的文字，判断指定关键字段是否在图片中出现。
不能根据参考文本、另一份合同或常识补全文字；看不清就返回 unreadable。
忽略印章、签名、页眉页脚、页码和水印。只输出 JSON，不输出解释。"""

_USER_PROMPT_TEMPLATE = """请在图片中读取条款附近实际可见的文字，并核验关键字段是否出现。

条款编号/标题：
{clause_label}

系统怀疑 OCR 侧漏识别了以下关键字段：
{missing_values}

用于定位的 OCR 当前文本（只用于定位，不可照抄补全）：
{current_text}

要求：
1. 只读取图片里实际可见的文字，不要猜测，不要根据另一份合同补全。
2. 重点查找上述关键字段是否在图片中可见。
3. 如果图片中可见缺失字段或其所在正文，status 输出 "found"，text 输出图片里实际可见的相关文字。
4. 如果图片中明确没有这些字段，status 输出 "absent"。
5. 如果图片模糊、遮挡、裁切，无法确认是否存在，status 输出 "unreadable"。
6. 如果该条款附近跨页，只输出图片中可见的相关文字。

输出严格 JSON：
{{
  "status": "found|absent|unreadable",
  "text": "只填写图片中实际可见的相关文字",
  "confidence": 0.0,
  "reason": "一句话说明判断依据"
}}"""

_KEY_FIELDS = {"amount", "date", "percentage", "contract_no", "party", "period", "rate"}
_MISSING_MARKERS = {"", "（未找到）", "(未找到)", "未找到", "none", "null"}


@dataclass
class EvidenceSubsetRepairResult:
    pair_id: str
    target_side: str
    status: str
    field: str
    missing_values: list[str]
    target_text: str
    found_text: str
    confidence: float
    pages: list[int]
    image_path: str
    reason: str
    consistency: str = "unknown"
    verified_consistent: bool = False
    raw_response: str | None = None


@dataclass
class _SubsetCandidate:
    pair: MatchedPair
    target_side: str
    target_clause: ClauseBlock
    field: str
    missing_values: list[str]


def repair_evidence_subsets(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
    left_pdf_path: str | Path,
    right_pdf_path: str | Path,
    run_dir: str | Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int = 200,
    max_repairs: int = 0,
) -> dict[str, EvidenceSubsetRepairResult]:
    """Verify OCR-side key-field subset mismatches against the original PDF."""
    candidates = _detect_candidates(pairs, left_map, right_map, evidence_map)
    if not candidates:
        return {}

    image_dir = Path(run_dir) / "evidence_subset_repair" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    left_pdf_path = Path(left_pdf_path)
    right_pdf_path = Path(right_pdf_path)

    results: dict[str, EvidenceSubsetRepairResult] = {}
    processed = 0
    for candidate in candidates:
        if max_repairs > 0 and processed >= max_repairs:
            break
        result = _repair_one(
            candidate=candidate,
            left_pdf_path=left_pdf_path,
            right_pdf_path=right_pdf_path,
            image_dir=image_dir,
            client=client,
            cache=cache,
            dpi=dpi,
        )
        if result:
            results[candidate.pair.pair_id] = result
            processed += 1

    if results:
        status_counts: dict[str, int] = {}
        consistent = 0
        for item in results.values():
            status_counts[item.status] = status_counts.get(item.status, 0) + 1
            if item.verified_consistent:
                consistent += 1
        logger.info(
            "关键字段子集局部核验: "
            f"{len(results)} 对，状态={status_counts}，原图可见且一致={consistent}"
        )
    return results


def repair_results_to_dict(results: dict[str, EvidenceSubsetRepairResult]) -> dict[str, dict[str, Any]]:
    return {pair_id: asdict(result) for pair_id, result in results.items()}


def repair_status(result: Any) -> str:
    if not result:
        return ""
    if hasattr(result, "__dataclass_fields__"):
        return getattr(result, "status", "") or ""
    if isinstance(result, dict):
        return result.get("status") or ""
    return ""


def repair_is_verified_consistent(result: Any) -> bool:
    if not result:
        return False
    if hasattr(result, "__dataclass_fields__"):
        return bool(getattr(result, "verified_consistent", False))
    if isinstance(result, dict):
        return bool(result.get("verified_consistent"))
    return False


def repair_issue_summary(result: Any) -> str:
    if hasattr(result, "__dataclass_fields__"):
        status = getattr(result, "status", "")
        side = getattr(result, "target_side", "")
        pages = getattr(result, "pages", []) or []
        values = getattr(result, "missing_values", []) or []
        reason = getattr(result, "reason", "") or ""
        image_path = getattr(result, "image_path", "") or ""
    elif isinstance(result, dict):
        status = result.get("status") or ""
        side = result.get("target_side") or ""
        pages = result.get("pages") or []
        values = result.get("missing_values") or []
        reason = result.get("reason") or ""
        image_path = result.get("image_path") or ""
    else:
        return ""
    side_label = "左侧" if side == "left" else "右侧" if side == "right" else "OCR侧"
    page_text = "、".join(str(p) for p in pages) if pages else "未知"
    value_text = "、".join(str(v) for v in values) if values else "关键字段"
    if status == "absent":
        return f"{side_label}第{page_text}页原图局部核验未发现字段“{value_text}”。"
    return (
        f"{side_label}第{page_text}页已对疑似漏抽字段“{value_text}”做原图局部核验，"
        f"但无法可靠确认字段是否存在（状态={status}，原因={reason or '未说明'}）。"
        f"建议人工核查原PDF或局部截图：{image_path}"
    )


def _detect_candidates(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    evidence_map: dict[str, list[EvidenceItem]],
) -> list[_SubsetCandidate]:
    candidates: list[_SubsetCandidate] = []
    for pair in pairs:
        if pair.match_type in ("missing_in_right", "extra_in_right", "attachment_parse_issue_pair"):
            continue
        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        if not lc or not rc:
            continue

        for item in evidence_map.get(pair.pair_id, []) or []:
            field = _evidence_field(item)
            if field not in _KEY_FIELDS:
                continue
            left_values = _split_evidence_values(_evidence_value(item, "left_value"))
            right_values = _split_evidence_values(_evidence_value(item, "right_value"))
            if not left_values and not right_values:
                continue

            if right_values < left_values:
                missing_side = "right"
                missing_values = sorted(left_values - right_values)
                target_clause = rc
            elif left_values < right_values:
                missing_side = "left"
                missing_values = sorted(right_values - left_values)
                target_clause = lc
            else:
                continue

            if not missing_values or not _is_ocr_clause(target_clause):
                continue
            if not _pair_is_local_enough(pair, lc, rc):
                continue
            if not _text_gap_is_plausible_ocr_miss(lc, rc, missing_side, field):
                continue

            candidates.append(_SubsetCandidate(
                pair=pair,
                target_side=missing_side,
                target_clause=target_clause,
                field=field,
                missing_values=missing_values,
            ))
            break
    return candidates


def _repair_one(
    candidate: _SubsetCandidate,
    left_pdf_path: Path,
    right_pdf_path: Path,
    image_dir: Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int,
) -> EvidenceSubsetRepairResult | None:
    pair = candidate.pair
    target_clause = candidate.target_clause
    pdf_path = right_pdf_path if candidate.target_side == "right" else left_pdf_path
    if not pdf_path.exists():
        logger.warning(f"关键字段子集核验跳过 {pair.pair_id}: PDF不存在 {pdf_path}")
        return None

    try:
        pages = _target_pages(target_clause, pdf_path)
        crop_path = _build_pages_crop(
            pdf_path=pdf_path,
            pages=pages,
            pair_id=pair.pair_id,
            target_side=candidate.target_side,
            image_dir=image_dir,
            dpi=dpi,
        )
    except Exception as exc:
        logger.warning(f"关键字段子集核验裁剪失败 {pair.pair_id}: {exc}")
        return EvidenceSubsetRepairResult(
            pair_id=pair.pair_id,
            target_side=candidate.target_side,
            status="error",
            field=candidate.field,
            missing_values=candidate.missing_values,
            target_text=target_clause.text or "",
            found_text="",
            confidence=0.0,
            pages=[],
            image_path="",
            reason=str(exc),
            consistency="not_applicable",
            verified_consistent=False,
        )

    prompt = _USER_PROMPT_TEMPLATE.format(
        clause_label=(target_clause.title or target_clause.clause_no or "未知条款"),
        missing_values="\n".join(f"- {value}" for value in candidate.missing_values),
        current_text=(target_clause.text or "")[:800],
    )
    image_hash = _sha256_file(crop_path)
    cache_key = FileCache.make_key(
        EVIDENCE_SUBSET_PROMPT_VERSION,
        pair.pair_id,
        candidate.target_side,
        candidate.field,
        ",".join(candidate.missing_values),
        ",".join(str(p) for p in pages),
        image_hash,
        normalize_for_compare(target_clause.text or "")[:300],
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
            logger.warning(f"关键字段子集核验VLM失败 {pair.pair_id}: {exc}")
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
    consistency, ok = _field_consistency(candidate.missing_values, found_text, status)
    return EvidenceSubsetRepairResult(
        pair_id=pair.pair_id,
        target_side=candidate.target_side,
        status=status,
        field=candidate.field,
        missing_values=candidate.missing_values,
        target_text=target_clause.text or "",
        found_text=found_text,
        confidence=confidence,
        pages=pages,
        image_path=str(crop_path),
        reason=reason,
        consistency=consistency,
        verified_consistent=ok,
        raw_response=raw_response,
    )


def _target_pages(clause: ClauseBlock, pdf_path: Path) -> list[int]:
    doc = fitz.open(str(pdf_path))
    try:
        page_count = len(doc)
    finally:
        doc.close()
    start = max(1, min(int(clause.page_start or 1), page_count))
    end = max(start, min(int(clause.page_end or start), page_count))
    pages = list(range(start, min(end + 1, page_count) + 1))
    return pages[:2] or [start]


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
    out_path = image_dir / f"{pair_id}_{target_side}_evidence_pages_{safe_pages}.png"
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


def _field_consistency(missing_values: list[str], found_text: str, status: str) -> tuple[str, bool]:
    if status != "found" or not found_text:
        return "not_applicable", False
    found_norm = normalize_for_compare(found_text or "")
    if not found_norm:
        return "empty_text", False

    hits = []
    for value in missing_values:
        value_norm = normalize_for_compare(value)
        if not value_norm:
            continue
        if value_norm in found_norm or _compact(value_norm) in _compact(found_norm):
            hits.append(value)
    if hits and len(hits) == len([v for v in missing_values if normalize_for_compare(v)]):
        return "missing_values_visible_in_pdf", True
    if hits:
        return "partial_missing_values_visible_in_pdf", False
    return "missing_values_not_found_in_pdf_text", False


def _pair_is_local_enough(pair: MatchedPair, left: ClauseBlock, right: ClauseBlock) -> bool:
    if (pair.match_confidence or 0) >= 0.75:
        return True
    if _same_clause_no(left, right):
        return True
    if abs((left.page_start or 0) - (right.page_start or 0)) <= 1 and (pair.match_confidence or 0) >= 0.60:
        return True
    return False


def _text_gap_is_plausible_ocr_miss(
    left: ClauseBlock,
    right: ClauseBlock,
    missing_side: str,
    field: str,
) -> bool:
    """Return true only for local OCR under-extraction, not whole-structure loss.

    The evidence-subset repair is meant for cases like: one OCR clause has the
    same opening text as its counterpart but misses a later amount/date/percent.
    It should not hide attachment/table pages where OCR only captured a title or
    signature fragment while the other side has a large body/table.
    """
    target = right if missing_side == "right" else left
    reference = left if missing_side == "right" else right
    target_norm = normalize_for_compare(target.text or "")
    reference_norm = normalize_for_compare(reference.text or "")
    if not target_norm or not reference_norm:
        return True

    target_compact = _compact(target_norm)
    reference_compact = _compact(reference_norm)
    ratio = len(target_compact) / max(len(reference_compact), 1)

    if _looks_like_large_structure_gap(target, reference, ratio, field):
        return False

    if target_compact and target_compact in reference_compact:
        return True
    if _prefix_overlap(target_compact, reference_compact):
        return True

    text_sim = similarity(target.text or "", reference.text or "")
    if ratio >= 0.45 and text_sim >= 0.68:
        return True
    if _same_clause_no(left, right) and ratio >= 0.35 and text_sim >= 0.60:
        return True
    return False


def _looks_like_large_structure_gap(
    target: ClauseBlock,
    reference: ClauseBlock,
    ratio: float,
    field: str,
) -> bool:
    if ratio >= 0.25:
        return False
    roles = {
        (getattr(target, "block_role", "") or ""),
        (getattr(reference, "block_role", "") or ""),
    }
    if roles & {"table", "appendix_body", "appendix_toc", "signature"}:
        return True
    target_text = normalize_for_compare(target.text or "")
    reference_text = normalize_for_compare(reference.text or "")
    if len(target_text) < 80 and len(reference_text) > 500:
        return True
    return False


def _prefix_overlap(target_compact: str, reference_compact: str) -> bool:
    if len(target_compact) < 40 or len(reference_compact) < 40:
        return False
    probe_len = min(len(target_compact), max(40, int(len(target_compact) * 0.85)))
    return target_compact[:probe_len] in reference_compact


def _same_clause_no(left: ClauseBlock, right: ClauseBlock) -> bool:
    l_no = _canonical_no(left.clause_no or "")
    r_no = _canonical_no(right.clause_no or "")
    return bool(l_no and r_no and l_no == r_no)


def _canonical_no(no: str) -> str:
    return (no or "").strip().replace("（", "(").replace("）", ")").rstrip("、．. ")


def _is_ocr_clause(clause: ClauseBlock) -> bool:
    ids = list(getattr(clause, "source_blocks", []) or [])
    ids.append(getattr(clause, "clause_id", "") or "")
    return any("_ocr_" in bid or "_scl_" in bid or bid.startswith(("left_scl_", "right_scl_")) for bid in ids)


def _split_evidence_values(value: str) -> set[str]:
    value = (value or "").strip()
    if _normalize_missing_marker(value) in _MISSING_MARKERS:
        return set()
    parts = re.split(r"[、,，;；\n]+", value)
    result = set()
    for part in parts:
        cleaned = part.strip()
        if _normalize_missing_marker(cleaned) in _MISSING_MARKERS:
            continue
        if cleaned:
            result.add(cleaned)
    return result


def _normalize_missing_marker(value: str) -> str:
    return (value or "").strip().lower()


def _evidence_field(item: Any) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, "field", "") or ""
    if isinstance(item, dict):
        return item.get("field") or ""
    return ""


def _evidence_value(item: Any, name: str) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, name, "") or ""
    if isinstance(item, dict):
        return item.get(name) or ""
    return ""


def _normalize_status(status: Any) -> str:
    value = str(status or "").strip()
    allowed = {"found", "absent", "unreadable", "error"}
    return value if value in allowed else "unreadable"


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _compact(text: str) -> str:
    return "".join((text or "").split())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

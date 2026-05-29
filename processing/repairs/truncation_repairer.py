from __future__ import annotations
"""Local VLM repair for suspected OCR page-bottom truncations."""

from dataclasses import asdict, dataclass
import hashlib
import logging
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from pmod.llm.qwen_client import QwenClient, extract_json_from_text
from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.repairs.truncation_detector import TruncationFlag
from pmod.utils.cache import FileCache
from pmod.utils.text_utils import normalize_for_compare, similarity

logger = logging.getLogger("pdf_compare")

TRUNCATION_REPAIR_PROMPT_VERSION = "trunc_repair_v1.0"

_SYSTEM_PROMPT = """你是合同扫描件局部 OCR 修复助手。
你的任务是只识别图片中实际可见的文字，不能根据另一份合同、上下文常识或提示词内容补全文字。
忽略印章、签名、页眉页脚、页码和水印。只输出 JSON，不输出解释。"""

_USER_PROMPT_TEMPLATE = """请识别图片中条款 {clause_no} 在当前页底部到下一页页首之间的实际可见文字。

要求：
1. 只识别图片里能看到的文字，不要猜测、不要根据参考合同补全。
2. 根据系统标记的截断位置，查找短侧已识别文本前后是否存在同一条款的可见续文或前文。
3. 如果找到了同一条款的续文或更完整正文，status 输出 "continued_text_found"，text 输出图片中可见的完整相关文字。
4. 如果图片中清楚显示该条款已经结束，且没有后续正文，status 输出 "clear_absence"。
5. 如果被印章、签字、模糊、裁切遮挡导致无法确认，status 输出 "unreadable"。
6. 忽略印章、签名、盖章文字、页眉页脚和页码。

系统标记的短侧位置关系：{relation}
裁剪说明：{crop_hint}

短侧 OCR 当前文本（仅用于定位，不可据此补全）：
{short_text}

输出严格 JSON：
{{
  "status": "continued_text_found|clear_absence|unreadable",
  "clause_no": "{clause_no}",
  "text": "只填写图片中实际可见的相关条款文字",
  "confidence": 0.0,
  "reason": "一句话说明判断依据"
}}"""


@dataclass
class TruncationRepairResult:
    pair_id: str
    side: str
    relation: str
    status: str
    original_text: str
    repaired_text: str
    confidence: float
    pages: list[int]
    image_path: str
    reason: str
    raw_response: str | None = None
    vlm_text: str = ""
    consistency: str = "unknown"
    consistent_with_long_text: bool = False


def repair_truncations(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    truncation_flags: dict[str, TruncationFlag],
    left_pdf_path: str | Path,
    right_pdf_path: str | Path,
    run_dir: str | Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int = 200,
    max_repairs: int = 0,
) -> dict[str, TruncationRepairResult]:
    """Repair flagged truncation pairs with a small local VLM crop."""
    if not truncation_flags:
        return {}

    pair_map = {p.pair_id: p for p in pairs}
    results: dict[str, TruncationRepairResult] = {}
    image_dir = Path(run_dir) / "truncation_repair" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for pair_id, flag in truncation_flags.items():
        if max_repairs > 0 and processed >= max_repairs:
            break
        pair = pair_map.get(pair_id)
        if not pair:
            continue
        result = _repair_one(
            pair=pair,
            flag=flag,
            left_map=left_map,
            right_map=right_map,
            left_pdf_path=Path(left_pdf_path),
            right_pdf_path=Path(right_pdf_path),
            image_dir=image_dir,
            client=client,
            cache=cache,
            dpi=dpi,
        )
        if result:
            results[pair_id] = result
            processed += 1

    if results:
        status_counts: dict[str, int] = {}
        consistent = 0
        for item in results.values():
            status_counts[item.status] = status_counts.get(item.status, 0) + 1
            if item.consistent_with_long_text:
                consistent += 1
        logger.info(
            "OCR截断局部修复: "
            f"{len(results)} 对，状态={status_counts}，与长侧一致={consistent}"
        )
    return results


def repair_results_to_dict(results: dict[str, TruncationRepairResult]) -> dict[str, dict[str, Any]]:
    return {pair_id: asdict(result) for pair_id, result in results.items()}


def repair_status(result: Any) -> str:
    if not result:
        return ""
    if hasattr(result, "__dataclass_fields__"):
        return getattr(result, "status", "") or ""
    if isinstance(result, dict):
        return result.get("status") or ""
    return ""


def repair_text(result: Any) -> str:
    if not result:
        return ""
    if hasattr(result, "__dataclass_fields__"):
        return getattr(result, "repaired_text", "") or ""
    if isinstance(result, dict):
        return result.get("repaired_text") or ""
    return ""


def repair_is_consistent(result: Any) -> bool:
    if not result:
        return False
    if hasattr(result, "__dataclass_fields__"):
        return bool(getattr(result, "consistent_with_long_text", False))
    if isinstance(result, dict):
        return bool(result.get("consistent_with_long_text"))
    return False


def _repair_one(
    pair: MatchedPair,
    flag: TruncationFlag,
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    left_pdf_path: Path,
    right_pdf_path: Path,
    image_dir: Path,
    client: QwenClient,
    cache: FileCache,
    dpi: int,
) -> TruncationRepairResult | None:
    short_side = _flag_value(flag, "short_side", "")
    relation = _flag_value(flag, "relation", "prefix") or "prefix"
    short_clause = right_map.get(pair.right_clause_id or "") if short_side == "right" else left_map.get(pair.left_clause_id or "")
    long_clause = left_map.get(pair.left_clause_id or "") if short_side == "right" else right_map.get(pair.right_clause_id or "")
    if not short_clause or not long_clause:
        return None

    pdf_path = right_pdf_path if short_side == "right" else left_pdf_path
    if not pdf_path.exists():
        logger.warning(f"OCR截断局部修复跳过 {pair.pair_id}: PDF不存在 {pdf_path}")
        return None

    try:
        crop_path, pages = _build_repair_crop(
            pdf_path=pdf_path,
            clause=short_clause,
            pair_id=pair.pair_id,
            image_dir=image_dir,
            dpi=dpi,
            relation=relation,
        )
    except Exception as exc:
        logger.warning(f"OCR截断局部裁剪失败 {pair.pair_id}: {exc}")
        return _error_result(pair, short_side, short_clause, [], "", str(exc))

    prompt = _USER_PROMPT_TEMPLATE.format(
        clause_no=(short_clause.clause_no or short_clause.title or "未知条款"),
        relation=relation,
        crop_hint=_crop_hint(relation),
        short_text=(short_clause.text or "")[:600],
    )
    image_hash = _sha256_file(crop_path)
    cache_key = FileCache.make_key(
        TRUNCATION_REPAIR_PROMPT_VERSION,
        pair.pair_id,
        short_side,
        ",".join(str(p) for p in pages),
        image_hash,
        prompt,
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
            logger.warning(f"OCR截断局部VLM失败 {pair.pair_id}: {exc}")
            return _error_result(pair, short_side, short_clause, pages, str(crop_path), str(exc))
        if not isinstance(parsed, dict):
            logger.warning(f"OCR截断局部VLM JSON解析失败 {pair.pair_id}")
            return TruncationRepairResult(
                pair_id=pair.pair_id,
                side=short_side,
                relation=relation,
                status="error",
                original_text=short_clause.text or "",
                repaired_text="",
                confidence=0.0,
                pages=pages,
                image_path=str(crop_path),
                reason="VLM返回非JSON或无法解析",
                raw_response=raw_response,
            )
        cached = parsed
        cache.set(cache_key, {"parsed": parsed, "raw_response": raw_response})
    else:
        raw_response = cached.get("raw_response")
        cached = cached.get("parsed", cached)

    status = _normalize_status(cached.get("status"))
    vlm_text = str(cached.get("text") or "").strip()
    repaired = _compose_repaired_text(
        original_text=short_clause.text or "",
        vlm_text=vlm_text,
        status=status,
    )
    confidence = _safe_float(cached.get("confidence"), 0.0)
    reason = str(cached.get("reason") or "").strip()
    consistency, is_consistent = _repair_consistency(
        original_text=short_clause.text or "",
        repaired_text=repaired,
        long_text=long_clause.text or "",
        status=status,
    )

    return TruncationRepairResult(
        pair_id=pair.pair_id,
        side=short_side,
        relation=relation,
        status=status,
        original_text=short_clause.text or "",
        repaired_text=repaired,
        confidence=confidence,
        pages=pages,
        image_path=str(crop_path),
        reason=reason,
        raw_response=raw_response,
        vlm_text=vlm_text,
        consistency=consistency,
        consistent_with_long_text=is_consistent,
    )


def _build_repair_crop(
    pdf_path: Path,
    clause: ClauseBlock,
    pair_id: str,
    image_dir: Path,
    dpi: int,
    relation: str = "prefix",
) -> tuple[Path, list[int]]:
    image_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    try:
        page_no = int(clause.page_end or clause.page_start or 1)
        page_no = max(1, min(page_no, len(doc)))
        pages = _pages_for_relation(page_no, len(doc), relation)

        out_path = image_dir / f"{pair_id}_{clause.source_file}_{relation}_p{page_no:03d}.png"
        if out_path.exists():
            return out_path, pages

        images = []
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for idx, current_page_no in enumerate(pages):
            page = doc[current_page_no - 1]
            rect = page.rect
            clip = _clip_for_relation(rect, page_no, current_page_no, relation)
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            images.append(img)

        width = max(img.width for img in images)
        height = sum(img.height for img in images)
        combined = Image.new("RGB", (width, height), "white")
        y = 0
        for img in images:
            combined.paste(img, (0, y))
            y += img.height
        combined.save(out_path)
        return out_path, pages
    finally:
        doc.close()


def _pages_for_relation(page_no: int, page_count: int, relation: str) -> list[int]:
    if relation == "suffix":
        pages = []
        if page_no > 1:
            pages.append(page_no - 1)
        pages.append(page_no)
        return pages
    if relation == "middle":
        pages = [page_no]
        if page_no < page_count:
            pages.append(page_no + 1)
        return pages
    pages = [page_no]
    if page_no < page_count:
        pages.append(page_no + 1)
    return pages


def _clip_for_relation(rect: fitz.Rect, anchor_page: int, current_page: int, relation: str) -> fitz.Rect:
    if relation == "suffix":
        if current_page < anchor_page:
            return fitz.Rect(rect.x0, rect.y0 + rect.height * 0.50, rect.x1, rect.y1)
        return fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + rect.height * 0.60)
    if relation == "middle":
        return fitz.Rect(rect.x0, rect.y0 + rect.height * 0.15, rect.x1, rect.y0 + rect.height * 0.85)
    if current_page == anchor_page:
        return fitz.Rect(rect.x0, rect.y0 + rect.height * 0.40, rect.x1, rect.y1)
    return fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + rect.height * 0.60)


def _crop_hint(relation: str) -> str:
    if relation == "suffix":
        return "短侧像是长侧后半段，已裁剪上一页下部和当前页上部，请查找短侧前面的可见前文。"
    if relation == "middle":
        return "短侧像是长侧中间片段，已裁剪当前页主要正文区域，请查找同一条款上下文。"
    return "短侧像是长侧开头片段，已裁剪当前页下部和下一页上部，请查找短侧后面的可见续文。"


def _repair_consistency(
    original_text: str,
    repaired_text: str,
    long_text: str,
    status: str,
) -> tuple[str, bool]:
    if status != "continued_text_found" or not repaired_text:
        return "not_applicable", False

    repaired_norm = normalize_for_compare(repaired_text)
    original_norm = normalize_for_compare(original_text)
    long_norm = normalize_for_compare(long_text)
    if not repaired_norm or not long_norm:
        return "empty_text", False

    probes = [repaired_norm]
    if original_norm and repaired_norm.startswith(original_norm[: max(20, min(len(original_norm), 80))]):
        probes.append(repaired_norm[len(original_norm):])
    probes.extend(_window_probes(repaired_norm))

    for probe in probes:
        probe = probe.strip()
        if len(probe) >= 20 and probe in long_norm:
            return "repaired_text_contained_in_long", True

    if len(repaired_norm) >= 40 and similarity(repaired_norm[:500], long_norm[:900]) >= 0.86:
        return "repaired_text_high_similarity", True

    if original_norm and long_norm.startswith(original_norm[: max(20, min(len(original_norm), 120))]):
        return "original_prefix_consistent_but_repair_uncertain", False

    return "not_consistent", False


def _compose_repaired_text(original_text: str, vlm_text: str, status: str) -> str:
    """Return the text used downstream for comparison.

    VLM may output either the full visible clause or only the continuation after
    the OCR truncation point. For comparison we need the best reconstructed
    short-side text, while the raw VLM text is preserved separately.
    """
    original = (original_text or "").strip()
    vlm = (vlm_text or "").strip()
    if status != "continued_text_found" or not vlm:
        return vlm
    if not original:
        return vlm

    original_norm = normalize_for_compare(original)
    vlm_norm = normalize_for_compare(vlm)
    if not vlm_norm:
        return original

    if _same_visible_text(original_norm, vlm_norm):
        return _prefer_longer_text(original, vlm)

    # VLM returned a fuller clause, not just the continuation.
    if _contains_probe(vlm_norm, original_norm, min_len=30):
        return vlm

    # VLM returned text already present near the end of the OCR text.
    if _contains_probe(original_norm, vlm_norm, min_len=20):
        return original

    # VLM returned only the continuation. This is common for page-bottom cuts,
    # e.g. original ends with "合同" and VLM returns "签订后7天。".
    return _join_continuation(original, vlm)


def _same_visible_text(left_norm: str, right_norm: str) -> bool:
    if not left_norm or not right_norm:
        return False
    shorter, longer = (left_norm, right_norm) if len(left_norm) <= len(right_norm) else (right_norm, left_norm)
    if not shorter:
        return False
    if longer.startswith(shorter) and (len(longer) - len(shorter)) <= 12:
        return True
    if shorter in longer and len(shorter) / max(len(longer), 1) >= 0.88:
        return True
    return similarity(shorter, longer) >= 0.92


def _prefer_longer_text(left: str, right: str) -> str:
    left_norm = normalize_for_compare(left)
    right_norm = normalize_for_compare(right)
    return right if len(right_norm) > len(left_norm) else left


def _contains_probe(haystack_norm: str, needle_norm: str, min_len: int) -> bool:
    if not haystack_norm or not needle_norm:
        return False
    probe_len = min(len(needle_norm), max(min_len, min(120, len(needle_norm))))
    if probe_len < min_len:
        return False
    probe = needle_norm[:probe_len]
    return probe in haystack_norm


def _join_continuation(original: str, continuation: str) -> str:
    left = original.rstrip()
    right = continuation.lstrip()
    if not left:
        return right
    if not right:
        return left

    # Chinese text should usually join directly. Add a single space only for
    # obvious ASCII word boundaries.
    if left[-1].isascii() and right[0].isascii() and left[-1].isalnum() and right[0].isalnum():
        return f"{left} {right}"
    return f"{left}{right}"


def _window_probes(text: str) -> list[str]:
    probes = []
    for start in (0, 20, 40, 80):
        if len(text) - start >= 40:
            probes.append(text[start:start + 160])
    return probes


def _normalize_status(status: Any) -> str:
    value = str(status or "").strip()
    allowed = {"continued_text_found", "clear_absence", "unreadable", "skipped", "error"}
    return value if value in allowed else "unreadable"


def _flag_value(flag: Any, name: str, default: Any = None) -> Any:
    if hasattr(flag, "__dataclass_fields__"):
        return getattr(flag, name, default)
    if isinstance(flag, dict):
        return flag.get(name, default)
    return default


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _error_result(
    pair: MatchedPair,
    side: str,
    clause: ClauseBlock,
    pages: list[int],
    image_path: str,
    reason: str,
) -> TruncationRepairResult:
    return TruncationRepairResult(
        pair_id=pair.pair_id,
        side=side,
        relation="unknown",
        status="error",
        original_text=clause.text or "",
        repaired_text="",
        confidence=0.0,
        pages=pages,
        image_path=image_path,
        reason=reason,
    )

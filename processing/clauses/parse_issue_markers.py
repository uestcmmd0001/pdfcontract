from __future__ import annotations

"""Shared OCR parse-failure marker contract."""

OCR_FAILED_MARKERS = ("[OCR失败", "OCR失败", "识别失败")
OCR_EMPTY_MARKER = "空结果"


def format_ocr_failure_text(reason: str | None = None) -> str:
    reason = (reason or OCR_EMPTY_MARKER).strip() or OCR_EMPTY_MARKER
    return f"[OCR失败: {reason}]"


def is_ocr_failure_text(text: str) -> bool:
    if not text:
        return False
    return any(marker in text for marker in OCR_FAILED_MARKERS) or OCR_EMPTY_MARKER in text


def parse_failure_reason(text: str) -> str | None:
    if not text:
        return None
    if any(marker in text for marker in OCR_FAILED_MARKERS):
        return "ocr_failed"
    if OCR_EMPTY_MARKER in text:
        return "ocr_failed_empty_result"
    return None

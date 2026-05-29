from __future__ import annotations
"""Excel 导出 — 生成差异清单。"""

import logging
from dataclasses import asdict
from pathlib import Path

from pmod.models.schemas import DiffResult, SuppressedDiff

logger = logging.getLogger("pdf_compare")

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    _OPENPYXL_AVAILABLE = True
except ImportError:
    _OPENPYXL_AVAILABLE = False


_SEVERITY_COLORS = {
    "high":   "FFCCCC",
    "medium": "FFF2CC",
    "low":    "E2EFDA",
    "none":   "FFFFFF",
}

_HEADERS = [
    "序号", "结果分层", "差异类型", "严重程度",
    "左侧页码", "右侧页码",
    "左侧原文", "右侧原文",
    "差异说明",
    "提取置信度", "匹配置信度", "存在置信度", "判断置信度", "置信等级",
    "是否需要人工复核", "复核原因",
    "diff_id", "pair_id",
]

_SUPPRESSED_HEADERS = [
    "序号", "抑制规则", "抑制原因", "原差异类型", "原严重程度",
    "左侧页码", "右侧页码",
    "左侧原文", "右侧原文",
    "匹配置信度", "判断置信度",
    "suppressed_id", "pair_id", "left_clause_id", "right_clause_id",
]


def export_excel(run_dir: str | Path, diff_results: list[DiffResult]) -> Path:
    output_path = Path(run_dir) / "output" / "diff_results.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not _OPENPYXL_AVAILABLE:
        logger.warning("openpyxl 未安装，跳过 Excel 导出")
        return output_path

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "确认差异"

    _write_sheet(ws, [d for d in diff_results if d.result_layer == "confirmed_diff"])
    _write_sheet(wb.create_sheet("需人工复核"), [d for d in diff_results if d.result_layer == "review_item"])
    _write_sheet(wb.create_sheet("解析异常"), [d for d in diff_results if d.result_layer == "parsing_issue"])

    wb.save(str(output_path))
    public_count = sum(1 for d in diff_results if d.result_layer != "merged_item")
    logger.info(f"正式 Excel 导出完成: {output_path} ({public_count} 条用户可见结果)")
    return output_path


def export_diagnostics_excel(
    run_dir: str | Path,
    diff_results: list[DiffResult],
    suppressed_diffs: list[SuppressedDiff] | None = None,
) -> Path:
    output_path = Path(run_dir) / "output" / "diff_diagnostics.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not _OPENPYXL_AVAILABLE:
        logger.warning("openpyxl 未安装，跳过诊断 Excel 导出")
        return output_path

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "已归并项"

    _write_sheet(ws, [d for d in diff_results if d.result_layer == "merged_item"])
    _write_sheet(wb.create_sheet("确认差异"), [d for d in diff_results if d.result_layer == "confirmed_diff"])
    _write_sheet(wb.create_sheet("需人工复核"), [d for d in diff_results if d.result_layer == "review_item"])
    _write_sheet(wb.create_sheet("解析异常"), [d for d in diff_results if d.result_layer == "parsing_issue"])
    _write_suppressed_sheet(wb.create_sheet("被抑制项"), suppressed_diffs or [])
    _write_sheet(wb.create_sheet("全部结果"), diff_results)

    wb.save(str(output_path))
    logger.info(f"诊断 Excel 导出完成: {output_path} ({len(diff_results)} 条内部结果)")
    return output_path


def _write_suppressed_sheet(ws, suppressed_diffs: list[SuppressedDiff]) -> None:
    header_font = Font(bold=True)
    for col, header in enumerate(_SUPPRESSED_HEADERS, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)

    fill = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
    for row_idx, diff in enumerate(suppressed_diffs, start=2):
        left_pages_str = ",".join(str(p) for p in diff.left_pages) if diff.left_pages else ""
        right_pages_str = ",".join(str(p) for p in diff.right_pages) if diff.right_pages else ""
        row_data = [
            row_idx - 1,
            diff.suppressed_by,
            diff.reason,
            diff.diff_type,
            _severity_label(diff.severity),
            left_pages_str,
            right_pages_str,
            diff.left_text[:500] if diff.left_text else "",
            diff.right_text[:500] if diff.right_text else "",
            round(diff.match_confidence, 3) if diff.match_confidence is not None else "",
            round(diff.diff_confidence, 3) if diff.diff_confidence is not None else "",
            diff.suppressed_id,
            diff.pair_id,
            diff.left_clause_id or "",
            diff.right_clause_id or "",
        ]

        for col, value in enumerate(row_data, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            cell.fill = fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    col_widths = [6, 28, 48, 18, 10, 10, 10, 50, 50, 12, 12, 20, 20, 24, 24]
    for col, width in enumerate(col_widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width

    ws.freeze_panes = "A2"


def _write_sheet(ws, diff_results: list[DiffResult]) -> None:
    # 表头
    header_font = Font(bold=True)
    for col, header in enumerate(_HEADERS, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)

    # 数据行
    for row_idx, diff in enumerate(diff_results, start=2):
        severity = diff.severity
        fill_color = _SEVERITY_COLORS.get(severity, "FFFFFF")
        fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type="solid")

        left_pages_str = ",".join(str(p) for p in diff.left_pages) if diff.left_pages else ""
        right_pages_str = ",".join(str(p) for p in diff.right_pages) if diff.right_pages else ""
        review_reasons_str = "；".join(diff.review_reasons) if diff.review_reasons else ""

        row_data = [
            row_idx - 1,
            _layer_label(diff.result_layer),
            diff.diff_type,
            _severity_label(severity),
            left_pages_str,
            right_pages_str,
            diff.left_text[:500] if diff.left_text else "",
            diff.right_text[:500] if diff.right_text else "",
            diff.summary,
            round(diff.extraction_confidence, 3),
            round(diff.match_confidence, 3) if diff.match_confidence is not None else "N/A（新增/缺失）",
            round(diff.presence_confidence, 3) if diff.presence_confidence is not None else "N/A（已匹配）",
            round(diff.diff_confidence, 3),
            diff.confidence_level,
            "是" if diff.need_human_review else "否",
            review_reasons_str,
            diff.diff_id,
            diff.pair_id,
        ]

        for col, value in enumerate(row_data, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            cell.fill = fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    # 列宽
    col_widths = [6, 14, 16, 10, 10, 10, 50, 50, 40, 12, 16, 16, 12, 10, 12, 30, 20, 20]
    for col, width in enumerate(col_widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width

    ws.freeze_panes = "A2"


def _severity_label(severity: str) -> str:
    return {"high": "高", "medium": "中", "low": "低", "none": "无"}.get(severity, severity)


def _layer_label(layer: str) -> str:
    return {
        "confirmed_diff": "确认差异",
        "review_item": "需人工复核",
        "merged_item": "已归并项",
        "parsing_issue": "解析异常",
    }.get(layer, layer or "需人工复核")

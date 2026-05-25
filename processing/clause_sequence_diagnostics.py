from __future__ import annotations
"""条款序列诊断 — 检测跳号、重复、顺序异常，生成 clause_reconstruction_diagnostics.json。"""

import json
import logging
import re
from pathlib import Path
from typing import Optional

from pmod.models.schemas import ClauseBlock

logger = logging.getLogger("pdf_compare")


def _parse_decimal_no(clause_no: str) -> Optional[tuple[int, ...]]:
    """将 7.2.1 解析为 (7, 2, 1)，用于顺序比较。"""
    try:
        parts = re.findall(r'\d+', clause_no)
        if parts:
            return tuple(int(p) for p in parts)
    except Exception:
        pass
    return None


def _detect_sequence_issues(clauses: list[ClauseBlock]) -> dict:
    """检测条款编号序列中的跳号、重复、顺序异常。"""
    decimal_nos = []
    seen_nos: dict[str, list[str]] = {}

    for c in clauses:
        no = (c.clause_no or "").strip()
        if not no:
            continue
        parsed = _parse_decimal_no(no)
        if parsed:
            decimal_nos.append((c.clause_id, no, parsed))
        seen_nos.setdefault(no, []).append(c.clause_id)

    duplicates = {no: ids for no, ids in seen_nos.items() if len(ids) > 1}

    skip_examples = []
    parent_groups: dict[str, list[tuple]] = {}
    for cid, no, parsed in decimal_nos:
        if len(parsed) >= 2:
            parent_key = ".".join(str(p) for p in parsed[:-1])
            parent_groups.setdefault(parent_key, []).append((cid, no, parsed))

    for parent, items in parent_groups.items():
        items.sort(key=lambda x: x[2])
        for i in range(1, len(items)):
            prev_last = items[i-1][2][-1]
            curr_last = items[i][2][-1]
            if curr_last - prev_last > 1:
                skip_examples.append({
                    "parent": parent,
                    "from": items[i-1][1],
                    "to": items[i][1],
                    "gap": curr_last - prev_last - 1,
                    "possible_missed": [
                        f"{parent}.{j}" for j in range(prev_last + 1, curr_last)
                    ],
                })

    order_errors = []
    prev_parsed = None
    prev_no = None
    for cid, no, parsed in decimal_nos:
        if prev_parsed and len(parsed) == len(prev_parsed):
            if parsed < prev_parsed:
                order_errors.append({
                    "clause_id": cid,
                    "clause_no": no,
                    "prev_clause_no": prev_no,
                })
        prev_parsed = parsed
        prev_no = no

    return {
        "possible_skip_count": len(skip_examples),
        "possible_duplicate_count": len(duplicates),
        "possible_order_error_count": len(order_errors),
        "skip_examples": skip_examples[:10],
        "duplicate_examples": {k: v for k, v in list(duplicates.items())[:10]},
        "order_error_examples": order_errors[:10],
    }


def _hierarchy_diagnostics(clauses: list[ClauseBlock]) -> dict:
    """统计层级信息填充质量。"""
    from pmod.utils.text_utils import _WEAK_NO_RE

    total = len(clauses)
    missing_parent = sum(1 for c in clauses if c.clause_no and not c.parent_no
                         and not _is_top_level(c.clause_no))
    missing_path = sum(1 for c in clauses if not c.clause_path)
    role_dist: dict[str, int] = {}
    for c in clauses:
        role = c.block_role or "unknown"
        role_dist[role] = role_dist.get(role, 0) + 1

    weak_nos = [c for c in clauses if c.clause_no and _WEAK_NO_RE.match(c.clause_no.strip())]
    weak_missing_parent = sum(1 for c in weak_nos if not c.parent_no)

    # path 长度统计
    path_lengths = [len(c.clause_path) for c in clauses]
    max_path_len = max(path_lengths) if path_lengths else 0
    long_path_threshold = 6
    long_paths = [c for c in clauses if len(c.clause_path) > long_path_threshold]

    return {
        "total_clauses": total,
        "missing_parent_no_count": missing_parent,
        "missing_clause_path_count": missing_path,
        "block_role_distribution": role_dist,
        "weak_clause_no_count": len(weak_nos),
        "weak_missing_parent_count": weak_missing_parent,
        "max_clause_path_length": max_path_len,
        "long_clause_path_count": len(long_paths),
        "long_clause_path_examples": [
            {
                "clause_id": c.clause_id,
                "page_start": c.page_start,
                "clause_no": c.clause_no,
                "parent_no": c.parent_no,
                "clause_path": c.clause_path,
                "block_role": c.block_role,
                "text_preview": (c.text or "")[:80],
            }
            for c in long_paths[:10]
        ],
    }


def _is_top_level(clause_no: str) -> bool:
    """判断是否是顶级条款（无父级）。"""
    import re
    no = clause_no.strip()
    # 小数编号有父级
    if re.match(r'^\d+\.\d+', no):
        return False
    return True


def _hierarchy_examples(clauses: list[ClauseBlock], page_range: tuple[int, int]) -> list[dict]:
    """提取指定页码范围内的层级示例。"""
    examples = []
    for c in clauses:
        if page_range[0] <= c.page_start <= page_range[1]:
            examples.append({
                "clause_id": c.clause_id,
                "page_start": c.page_start,
                "clause_no": c.clause_no,
                "title": (c.title or "")[:40],
                "parent_no": c.parent_no,
                "clause_path": c.clause_path,
                "block_role": c.block_role,
                "text_preview": (c.text or "")[:80],
            })
    return examples[:20]
    """检测条款编号序列中的跳号、重复、顺序异常。"""
    decimal_nos = []  # (clause_id, clause_no, parsed_tuple)
    seen_nos: dict[str, list[str]] = {}  # clause_no -> [clause_id]

    for c in clauses:
        no = (c.clause_no or "").strip()
        if not no:
            continue
        parsed = _parse_decimal_no(no)
        if parsed:
            decimal_nos.append((c.clause_id, no, parsed))
        seen_nos.setdefault(no, []).append(c.clause_id)

    # 重复编号
    duplicates = {no: ids for no, ids in seen_nos.items() if len(ids) > 1}

    # 跳号检测（只对同一父编号下的子条款）
    skip_examples = []
    parent_groups: dict[str, list[tuple]] = {}
    for cid, no, parsed in decimal_nos:
        if len(parsed) >= 2:
            parent_key = ".".join(str(p) for p in parsed[:-1])
            parent_groups.setdefault(parent_key, []).append((cid, no, parsed))

    for parent, items in parent_groups.items():
        items.sort(key=lambda x: x[2])
        for i in range(1, len(items)):
            prev_last = items[i-1][2][-1]
            curr_last = items[i][2][-1]
            if curr_last - prev_last > 1:
                skip_examples.append({
                    "parent": parent,
                    "from": items[i-1][1],
                    "to": items[i][1],
                    "gap": curr_last - prev_last - 1,
                    "possible_missed": [
                        f"{parent}.{j}" for j in range(prev_last + 1, curr_last)
                    ],
                })

    # 顺序异常（后出现的编号比前面的小）
    order_errors = []
    prev_parsed = None
    prev_no = None
    for cid, no, parsed in decimal_nos:
        if prev_parsed and len(parsed) == len(prev_parsed):
            if parsed < prev_parsed:
                order_errors.append({
                    "clause_id": cid,
                    "clause_no": no,
                    "prev_clause_no": prev_no,
                })
        prev_parsed = parsed
        prev_no = no

    return {
        "possible_skip_count": len(skip_examples),
        "possible_duplicate_count": len(duplicates),
        "possible_order_error_count": len(order_errors),
        "skip_examples": skip_examples[:10],
        "duplicate_examples": {k: v for k, v in list(duplicates.items())[:10]},
        "order_error_examples": order_errors[:10],
    }


def build_clause_reconstruction_diagnostics(
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    left_ocr_diag: Optional[dict],
    right_ocr_diag: Optional[dict],
) -> dict:
    """生成完整的条款重建诊断报告。"""
    left_seq = _detect_sequence_issues(left_clauses)
    right_seq = _detect_sequence_issues(right_clauses)
    left_hier = _hierarchy_diagnostics(left_clauses)
    right_hier = _hierarchy_diagnostics(right_clauses)

    left_diag = left_ocr_diag or {}
    right_diag = right_ocr_diag or {}

    return {
        "left": {
            "total_clauses": len(left_clauses),
            "ocr_structured_success_pages": left_diag.get("structured_success_pages", 0),
            "ocr_fallback_pages": left_diag.get("fallback_pages", 0),
            "ocr_fallback_reasons": left_diag.get("fallback_reasons", {}),
            "clauses_from_structured_ocr": left_diag.get("clauses_from_structured_ocr", 0),
            "clauses_from_fallback": left_diag.get("clauses_from_fallback", 0),
            "sequence": left_seq,
            "hierarchy": left_hier,
            "hierarchy_examples_p12": _hierarchy_examples(left_clauses, (11, 13)),
            "hierarchy_examples_p31": _hierarchy_examples(left_clauses, (30, 33)),
        },
        "right": {
            "total_clauses": len(right_clauses),
            "ocr_structured_success_pages": right_diag.get("structured_success_pages", 0),
            "ocr_fallback_pages": right_diag.get("fallback_pages", 0),
            "ocr_fallback_reasons": right_diag.get("fallback_reasons", {}),
            "clauses_from_structured_ocr": right_diag.get("clauses_from_structured_ocr", 0),
            "clauses_from_fallback": right_diag.get("clauses_from_fallback", 0),
            "sequence": right_seq,
            "hierarchy": right_hier,
            "hierarchy_examples_p12": _hierarchy_examples(right_clauses, (11, 13)),
            "hierarchy_examples_p31": _hierarchy_examples(right_clauses, (30, 33)),
        },
        "notes": [
            "跳号只作为诊断提示，不直接判定差异。",
            "possible_skip_count 高说明 OCR 可能漏识别了部分条款编号。",
            "possible_duplicate_count 高说明弱编号（1/2/3）在多章节重复出现，属正常情况。",
            "hierarchy.missing_parent_no_count 高说明层级推断覆盖不足，需要检查 update_context_stack 逻辑。",
        ],
    }


def save_clause_reconstruction_diagnostics(
    run_dir: str | Path,
    left_clauses: list[ClauseBlock],
    right_clauses: list[ClauseBlock],
    left_ocr_diag: Optional[dict] = None,
    right_ocr_diag: Optional[dict] = None,
    left_absorbed: Optional[list[dict]] = None,
    right_absorbed: Optional[list[dict]] = None,
    left_attachment_merges: Optional[list[dict]] = None,
    right_attachment_merges: Optional[list[dict]] = None,
) -> Path:
    diag = build_clause_reconstruction_diagnostics(
        left_clauses, right_clauses, left_ocr_diag, right_ocr_diag
    )

    # 续段吸收诊断
    diag["continuation_absorption"] = {
        "left_absorbed_count": len(left_absorbed or []),
        "right_absorbed_count": len(right_absorbed or []),
        "left_absorbed_examples": (left_absorbed or [])[:10],
        "right_absorbed_examples": (right_absorbed or [])[:10],
    }

    # 附件跨页表格合并诊断
    diag["attachment_table_merge"] = {
        "left_merged_count": len(left_attachment_merges or []),
        "right_merged_count": len(right_attachment_merges or []),
        "left_examples": (left_attachment_merges or [])[:10],
        "right_examples": (right_attachment_merges or [])[:10],
    }

    out_path = Path(run_dir) / "intermediate" / "clause_reconstruction_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

    l = diag["left"]
    r = diag["right"]
    logger.info(
        f"条款重建诊断: 左侧条款={l['total_clauses']} "
        f"(结构化={l['clauses_from_structured_ocr']} fallback={l['clauses_from_fallback']}) | "
        f"右侧条款={r['total_clauses']} "
        f"(结构化={r['clauses_from_structured_ocr']} fallback={r['clauses_from_fallback']})"
    )
    if r["sequence"]["possible_skip_count"] > 0:
        logger.warning(
            f"右侧条款序列疑似跳号 {r['sequence']['possible_skip_count']} 处，"
            f"建议检查 clause_reconstruction_diagnostics.json"
        )
    logger.info(f"clause_reconstruction_diagnostics.json 已保存: {out_path}")
    return out_path

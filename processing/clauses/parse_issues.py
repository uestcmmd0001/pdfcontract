from __future__ import annotations

"""Parse issue extraction and result conversion helpers."""

from pmod.processing.clauses.parse_issue_markers import parse_failure_reason

def _split_parse_issue_clauses(clauses, side: str):
    """把 OCR 失败/空结果块从正常条款中剥离。"""
    normal = []
    issues = []
    for clause in clauses:
        reason = _parse_issue_reason(clause)
        if not reason:
            normal.append(clause)
            continue

        text = (clause.text or "").strip()
        issues.append({
            "side": side,
            "page": clause.page_start,
            "page_end": clause.page_end,
            "reason": reason,
            "clause_ids": [clause.clause_id],
            "count": 1,
            "text_preview": text[:120],
        })
    return normal, issues


def _ensure_unique_clause_ids(clauses) -> None:
    """OCR fallback may reuse clause_id across pages; make ids unique before matcher maps are built."""
    seen: dict[str, int] = {}
    for clause in clauses:
        cid = getattr(clause, "clause_id", "") or ""
        if not cid:
            continue
        seen[cid] = seen.get(cid, 0) + 1
        if seen[cid] == 1:
            continue
        page = getattr(clause, "page_start", None) or 0
        source_blocks = getattr(clause, "source_blocks", []) or []
        suffix = source_blocks[0] if source_blocks else f"p{page}"
        clause.clause_id = f"{cid}__{suffix}__{seen[cid]}"


def _parse_issue_reason(clause) -> str | None:
    text = (getattr(clause, "text", "") or "").strip()
    return parse_failure_reason(text)


def _merge_parse_issues(issues: list[dict]) -> list[dict]:
    """按 side + page + reason 合并解析失败块，兼容重复 clause_id。"""
    merged: dict[tuple, dict] = {}
    for issue in issues:
        key = (issue.get("side"), issue.get("page"), issue.get("reason"))
        item = merged.setdefault(key, {
            "side": issue.get("side"),
            "page": issue.get("page"),
            "page_end": issue.get("page_end") or issue.get("page"),
            "reason": issue.get("reason"),
            "clause_ids": [],
            "count": 0,
            "text_preview": issue.get("text_preview") or "",
        })
        item["page_end"] = max(item.get("page_end") or item["page"], issue.get("page_end") or issue.get("page") or 0)
        item["count"] += int(issue.get("count") or 1)
        item["clause_ids"].extend(issue.get("clause_ids") or [])
        if not item["text_preview"] and issue.get("text_preview"):
            item["text_preview"] = issue["text_preview"]
    return list(merged.values())


def _build_parse_issue_results(parse_issues: list[dict], start_index: int = 0):
    """把匹配前剥离的解析失败块转成最终 DiffResult。"""
    from pmod.models.schemas import DiffResult

    results = []
    for idx, issue in enumerate(parse_issues, start=start_index + 1):
        side = issue.get("side") or "unknown"
        page = issue.get("page")
        page_end = issue.get("page_end") or page
        pages = list(range(page, page_end + 1)) if page else []
        side_label = "左侧" if side == "left" else "右侧" if side == "right" else "未知侧"
        count = int(issue.get("count") or 1)
        reason = issue.get("reason") or "parse_failed"
        reason_label = {
            "ocr_failed": "OCR失败",
            "ocr_failed_empty_result": "OCR失败/空结果",
        }.get(reason, reason)

        summary = (
            f"{side_label}第{page}页{reason_label}，"
            f"{count}个失败识别块已合并，无法自动判断该页是否存在新增、缺失或修改内容，"
            "请人工核查原PDF。"
        )
        diff_type = "解析异常/OCR失败"
        review_reason = "OCR解析失败，无法自动判断该页内容，需人工核查原PDF"
        text_preview = issue.get("text_preview") or f"[{reason_label}]"

        results.append(DiffResult(
            diff_id=f"diff_{idx:04d}",
            pair_id=f"parse_issue_{idx:04d}",
            diff_type=diff_type,
            severity="medium",
            summary=summary,
            details=[{
                "side": side,
                "page": page,
                "reason": reason,
                "count": count,
                "clause_ids": issue.get("clause_ids") or [],
            }],
            left_text=text_preview if side == "left" else "",
            right_text=text_preview if side == "right" else "",
            left_pages=pages if side == "left" else [],
            right_pages=pages if side == "right" else [],
            extraction_confidence=0.0,
            match_confidence=None,
            diff_confidence=0.0,
            presence_confidence=None,
            confidence_level="low",
            need_human_review=True,
            review_reasons=[review_reason],
            result_layer="parsing_issue",
        ))

    return results


from __future__ import annotations

"""Result-layer classification and noise-shaping helpers."""

import re

from pmod.processing.clauses.parse_issue_markers import OCR_FAILED_MARKERS, is_ocr_failure_text

def _classify_result_layer(
    pair,
    lc,
    rc,
    diff_type: str,
    summary: str,
    match_conf,
    diff_conf: float,
    need_review: bool,
    key_field_conflict: bool = False,
) -> str:
    """将输出分层：确认差异 / 复核项 / 解析异常。"""
    if key_field_conflict:
        return "confirmed_diff"

    def _text(clause) -> str:
        return (clause.text or "") if clause else ""

    def _is_ocr_failure(clause) -> bool:
        text = _text(clause)
        return is_ocr_failure_text(text)

    def _is_top_section_title(clause) -> bool:
        if not clause:
            return False
        no = (clause.clause_no or "").strip()
        title = (clause.title or "").strip()
        text = _text(clause).strip()
        normalized = "".join(text.split())
        if len(normalized) > 40:
            return False
        if not re.match(r"^第[一二三四五六七八九十百]+部分$", no):
            return False
        return normalized in {
            no,
            f"{no}{title.replace(' ', '')}",
            title.replace(" ", ""),
        } or normalized.startswith(no)

    if _is_ocr_failure(lc) or _is_ocr_failure(rc):
        return "parsing_issue"

    if pair.match_type in ("extra_in_right", "missing_in_right") and (
        _is_top_section_title(lc) or _is_top_section_title(rc)
    ):
        return "parsing_issue"

    if pair.match_type in (
        "covered_by_parent",
        "repaired_unmatched_pair",
        "appendix_local_match",
        "attachment_parse_issue_pair",
        "parent_to_children",
        "children_to_parent",
    ):
        return "parsing_issue" if pair.match_type == "attachment_parse_issue_pair" else "merged_item"

    if pair.match_type in ("extra_in_right", "missing_in_right"):
        return "review_item"

    suspicious_markers = ("疑似", "OCR", "遮挡", "目录错配", "人工复核", "未匹配")
    if any(marker in (diff_type or "") or marker in (summary or "") for marker in suspicious_markers):
        return "review_item"

    if match_conf is not None and match_conf < 0.85:
        return "review_item"

    if diff_conf < 0.80:
        return "review_item"

    if diff_type in ("实质变化", "新增", "缺失", "非实质差异"):
        return "confirmed_diff"

    if need_review:
        return "review_item"

    return "review_item"


def _should_suppress_repaired_truncation(pair, truncation_repairs: dict) -> bool:
    repair = truncation_repairs.get(pair.pair_id) if truncation_repairs else None
    if not repair:
        return False
    from pmod.processing.repairs.truncation_repairer import repair_is_consistent, repair_status

    return repair_status(repair) == "continued_text_found" and repair_is_consistent(repair)


def _should_suppress_orphan_presence(pair, orphan_presence_repairs: dict) -> bool:
    repair = orphan_presence_repairs.get(pair.pair_id) if orphan_presence_repairs else None
    if not repair:
        return False
    from pmod.processing.repairs.orphan_presence_repairer import repair_is_present_and_consistent

    return repair_is_present_and_consistent(repair)


def _should_suppress_evidence_subset(pair, evidence_subset_repairs: dict) -> bool:
    repair = evidence_subset_repairs.get(pair.pair_id) if evidence_subset_repairs else None
    if not repair:
        return False
    from pmod.processing.repairs.evidence_subset_repairer import repair_is_verified_consistent

    return repair_is_verified_consistent(repair)


def _looks_like_evidence_subset_issue(pair, evidence_subset_repairs: dict) -> str | None:
    repair = evidence_subset_repairs.get(pair.pair_id) if evidence_subset_repairs else None
    if not repair:
        return None
    from pmod.processing.repairs.evidence_subset_repairer import repair_issue_summary, repair_status

    status = repair_status(repair)
    if status == "found" and _should_suppress_evidence_subset(pair, evidence_subset_repairs):
        return (
            "关键字段疑似由OCR漏抽造成，已在原PDF局部图像中找到对应字段且与对侧一致；"
            "未纳入合同差异判断。"
        )
    if status in ("unreadable", "error"):
        return repair_issue_summary(repair)
    return None


def _looks_like_orphan_presence_issue(pair, orphan_presence_repairs: dict) -> str | None:
    repair = orphan_presence_repairs.get(pair.pair_id) if orphan_presence_repairs else None
    if not repair:
        return None
    from pmod.processing.repairs.orphan_presence_repairer import repair_issue_summary, repair_status

    status = repair_status(repair)
    if status == "found" and _should_suppress_orphan_presence(pair, orphan_presence_repairs):
        return (
            "落单缺失/新增项已在对侧PDF原图局部区域找到可见对应文字，且与本侧条款一致；"
            "未纳入合同差异判断。"
        )
    if status in ("unreadable", "error"):
        return repair_issue_summary(repair)
    return None


def _looks_like_truncation_repair_issue(pair, truncation_repairs: dict) -> str | None:
    repair = truncation_repairs.get(pair.pair_id) if truncation_repairs else None
    if not repair:
        return None
    if hasattr(repair, "__dataclass_fields__"):
        status = getattr(repair, "status", "")
        side = getattr(repair, "side", "")
        pages = getattr(repair, "pages", []) or []
        reason = getattr(repair, "reason", "")
        image_path = getattr(repair, "image_path", "")
    elif isinstance(repair, dict):
        status = repair.get("status") or ""
        side = repair.get("side") or ""
        pages = repair.get("pages") or []
        reason = repair.get("reason") or ""
        image_path = repair.get("image_path") or ""
    else:
        return None

    if status not in ("unreadable", "error"):
        return None
    side_label = "左侧" if side == "left" else "右侧" if side == "right" else "短侧"
    page_text = "、".join(str(p) for p in pages) if pages else "未知"
    return (
        f"{side_label}疑似OCR跨页/页底截断，已对第{page_text}页附近做局部扩展识别，"
        f"但仍无法可靠读取或确认续文（状态={status}，原因={reason or '未说明'}）。"
        f"未纳入合同差异判断，建议人工核查局部截图或原PDF。局部截图：{image_path}"
    )


def _looks_like_truncation_issue(pair, lc, rc, truncation_flags: dict, truncation_repairs: dict | None = None) -> str | None:
    flag = truncation_flags.get(pair.pair_id) if truncation_flags else None
    if not flag or not lc or not rc:
        return None
    repair = (truncation_repairs or {}).get(pair.pair_id)
    if repair:
        if _should_suppress_repaired_truncation(pair, truncation_repairs or {}):
            return (
                "OCR文本疑似截断，局部扩展识别已找到续文，且修复文本与对侧一致；"
                "未纳入合同差异判断。"
            )
        if _looks_like_truncation_repair_issue(pair, truncation_repairs or {}):
            return None
        status = repair.get("status") if isinstance(repair, dict) else getattr(repair, "status", "")
        if status == "clear_absence":
            return None
    if hasattr(flag, "__dataclass_fields__"):
        suspected = getattr(flag, "suspected", False)
        short_side = getattr(flag, "short_side", "")
        ratio = getattr(flag, "length_ratio", 0)
        reason = getattr(flag, "reason", "")
    elif isinstance(flag, dict):
        suspected = bool(flag.get("suspected"))
        short_side = flag.get("short_side", "")
        ratio = flag.get("length_ratio", 0)
        reason = flag.get("reason", "")
    else:
        return None
    if not suspected:
        return None

    from pmod.utils.text_utils import normalize_for_compare
    left_norm = normalize_for_compare(getattr(lc, "text", "") or "")
    right_norm = normalize_for_compare(getattr(rc, "text", "") or "")
    if not left_norm or not right_norm:
        return None
    short_norm, long_norm = (left_norm, right_norm) if len(left_norm) <= len(right_norm) else (right_norm, left_norm)
    if not _prefix_consistent_for_truncation(short_norm, long_norm):
        return None
    return (
        "OCR文本疑似在页底或跨页处截断；两侧共同可见部分一致，"
        "短侧后续内容未被可靠识别，未纳入合同差异判断。"
        f"建议核查原件或重新解析该页附近内容。（短侧={short_side}，长度比例={ratio}，原因={reason}）"
    )


def _prefix_consistent_for_truncation(short_norm: str, long_norm: str) -> bool:
    for trim in (5, 10, 15, 20, 30):
        probe_len = max(20, len(short_norm) - trim)
        probe = short_norm[:probe_len]
        if long_norm.startswith(probe):
            return True
        compact_probe = "".join(probe.split())
        compact_long = "".join(long_norm.split())
        if len(compact_probe) >= 20 and compact_long.startswith(compact_probe):
            return True
    return False


def _looks_like_attachment_parse_issue(pair, lc, rc, left_map, right_map, parse_issues: list[dict]) -> str | None:
    if pair.match_type not in ("missing_in_right", "extra_in_right"):
        return None
    clause = lc if lc else rc
    if not clause:
        return None
    role = getattr(clause, "block_role", None) or ""
    path = getattr(clause, "clause_path", []) or []
    no = (getattr(clause, "clause_no", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    if not (
        role.startswith("appendix")
        or no.startswith("附件")
        or any(str(item).startswith("附件") for item in path)
        or text.startswith("附件")
    ):
        return None

    side_label = "右侧" if pair.match_type == "missing_in_right" else "左侧"
    issue_side = "right" if pair.match_type == "missing_in_right" else "left"
    page = getattr(clause, "page_start", 0) or 0

    failure_pages = sorted({
        int(issue.get("page") or 0)
        for issue in parse_issues
        if issue.get("side") == issue_side
        and str(issue.get("reason") or "").startswith("ocr_failed")
        and abs(int(issue.get("page") or 0) - page) <= 10
    })
    if not failure_pages:
        return None
    pages = "、".join(str(p) for p in failure_pages[:6])
    title = (getattr(clause, "title", None) or no or "附件条款").strip()
    return (
        f"{side_label}附件相关页面存在OCR失败或空结果（附近失败页：{pages}），"
        f"当前“{title}”无法自动确认是真实缺失/新增，需人工核查附件原页。"
    )


def _looks_like_signature_info_issue(pair, lc, rc) -> str | None:
    if pair.match_type not in ("missing_in_right", "extra_in_right"):
        return None
    clause = rc if pair.match_type == "extra_in_right" else lc
    if not clause or not _is_signature_info_clause(clause):
        return None
    side_label = "右侧" if pair.match_type == "extra_in_right" else "左侧"
    page = getattr(clause, "page_start", None)
    return (
        f"{side_label}第{page}页为签署/盖章/主体信息块，未作为合同正文条款参与匹配；"
        "请人工核查签署、盖章和主体信息是否符合要求。"
    )


def _is_signature_info_clause(clause) -> bool:
    role = (getattr(clause, "block_role", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    no = (getattr(clause, "clause_no", None) or "").strip()
    if role == "signature":
        return True
    if no:
        return False
    hits = sum(
        1 for kw in (
            "本页为签署页", "发包人：", "承包人：", "发包人:", "承包人:",
            "盖章", "法定代表人", "授权代表", "纳税人身份", "开户银行",
        )
        if kw in text
    )
    return hits >= 2


def _looks_like_ocr_truncation_issue(
    pair,
    lc,
    rc,
    diff_type: str,
    left_text: str,
    right_text: str,
) -> bool:
    """把 OCR 可见片段导致的“新增/缺失/实质变化”降为人工复核。"""
    if diff_type not in ("新增", "缺失", "实质变化", "内容缺失"):
        return False
    if not lc or not rc:
        return False
    if pair.match_type not in (
        "low_confidence", "covered_by_parent", "repaired_unmatched_pair",
        "appendix_local_match", "attachment_parse_issue_pair",
        "parent_to_children", "children_to_parent", "clause_no", "title",
    ):
        return False

    def _ocr_like(clause) -> bool:
        source_blocks = getattr(clause, "source_blocks", []) or []
        if any("_ocr_" in bid or "_scl_" in bid for bid in source_blocks):
            return True
        text = clause.text or ""
        if "[文字不可见]" in text:
            return True
        return any(marker in text for marker in OCR_FAILED_MARKERS)

    if not (_ocr_like(lc) or _ocr_like(rc)):
        return False

    from pmod.utils.text_utils import normalize_for_compare, similarity

    l_norm = normalize_for_compare(left_text or "")
    r_norm = normalize_for_compare(right_text or "")
    if not l_norm or not r_norm:
        return True

    short, long = (l_norm, r_norm) if len(l_norm) <= len(r_norm) else (r_norm, l_norm)
    if len(short) < 20:
        return True

    if short in long:
        return True
    if len(short) >= 40 and short[:80] in long:
        return True
    if similarity(short[:300], long[:500]) >= 0.82 and len(short) / max(len(long), 1) < 0.65:
        return True

    return False

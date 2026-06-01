from __future__ import annotations

"""Assemble LLM pair judgments into final DiffResult objects."""

import logging
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from pmod.processing.results.key_fields import (
    _has_high_sensitivity_field,
    _has_key_field_conflict,
    _key_field_diff_type,
    _key_field_summary,
)
from pmod.processing.results.layers import (
    _classify_result_layer,
    _looks_like_attachment_parse_issue,
    _looks_like_evidence_subset_issue,
    _looks_like_ocr_truncation_issue,
    _looks_like_orphan_presence_issue,
    _looks_like_signature_info_issue,
    _looks_like_truncation_issue,
    _looks_like_truncation_repair_issue,
    _should_suppress_orphan_presence,
    _should_suppress_repaired_truncation,
    _should_suppress_evidence_subset,
)

logger = logging.getLogger("pdf_compare")

def merge_results(
    pairs, left_map, right_map, llm_results,
    ext_thr, match_thr, diff_thr,
    parse_issues=None,
    truncation_flags=None,
    truncation_repairs=None,
    orphan_presence_repairs=None,
    evidence_subset_repairs=None,
    parse_anomaly_rematch_results=None,
    evidence_map=None,
    include_suppressed: bool = False,
):
    aligned_group_pair_ids = _detect_covered_parent_aligned_groups(
        pairs, left_map, right_map, evidence_map or {}
    )
    table_fragment_coverages = _detect_orphan_table_fragments_covered_by_opposite_tables(
        pairs, left_map, right_map, evidence_map or {}
    )
    llm_map = {r.pair_id: r for r in llm_results}
    diff_results = []
    suppressed_diffs = []
    diff_counter = 0
    suppressed_counter = 0
    parent_cover_groups = _detect_parent_group_cover_pairs(pairs, left_map, right_map)
    rematch_results = parse_anomaly_rematch_results or {}

    for pair in pairs:
        llm = llm_map.get(pair.pair_id)
        if _should_skip_llm_result(llm):
            continue

        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")
        evidence_items = evidence_map.get(pair.pair_id, []) if evidence_map else []

        if _should_suppress_repaired_truncation(pair, truncation_repairs or {}):
            logger.info(f"OCR截断局部修复一致，跳过报告: {pair.pair_id}")
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                suppressed_by="local_truncation_repair_verified",
                reason="OCR截断局部扩展识别已找到续文，且修复文本与对侧一致",
                details={"repair": _plain((truncation_repairs or {}).get(pair.pair_id))},
            ))
            continue
        if _should_suppress_orphan_presence(pair, orphan_presence_repairs or {}):
            logger.info(f"落单项局部可见性核验一致，跳过报告: {pair.pair_id}")
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                suppressed_by="orphan_presence_verified",
                reason="落单缺失/新增项已在对侧PDF原图局部区域找到可见对应文字，且与本侧条款一致",
                details={"repair": _plain((orphan_presence_repairs or {}).get(pair.pair_id))},
            ))
            continue
        if _should_suppress_evidence_subset(pair, evidence_subset_repairs or {}):
            logger.info(f"关键字段子集局部核验一致，跳过报告: {pair.pair_id}")
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                suppressed_by="evidence_subset_verified",
                reason="关键字段疑似OCR漏抽，已在原PDF局部图像中找到对应字段且与对侧一致",
                details={"repair": _plain((evidence_subset_repairs or {}).get(pair.pair_id))},
            ))
            continue
        if pair.pair_id in aligned_group_pair_ids:
            logger.info(f"父块覆盖组文本对齐，跳过报告: {pair.pair_id}")
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                suppressed_by="covered_parent_text_aligned",
                reason="一组子条款的拼接文本与对侧父块/合并块归一化后一致，确认是切块粒度差异不是合同差异",
                details={"group": aligned_group_pair_ids[pair.pair_id]},
            ))
            continue
        if pair.pair_id in table_fragment_coverages:
            logger.info(f"落单表格碎片被对侧大表覆盖，跳过报告: {pair.pair_id}")
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                suppressed_by="table_fragment_covered_by_opposite_table",
                reason="落单表格碎片的关键行内容已被对侧邻近大表覆盖，确认是表格分页/切块粒度差异，不作为新增或缺失输出",
                details={"coverage": table_fragment_coverages[pair.pair_id]},
            ))
            continue

        rematch_result = rematch_results.get(pair.pair_id)
        if rematch_result is not None:
            handled = _handle_rematch_result(
                rematch_result=rematch_result,
                pair=pair,
                lc=lc,
                rc=rc,
                llm=llm,
                evidence_items=evidence_items,
                diff_counter=diff_counter,
                suppressed_counter=suppressed_counter,
                diff_results=diff_results,
                suppressed_diffs=suppressed_diffs,
            )
            if handled.get("consumed"):
                diff_counter = handled["diff_counter"]
                suppressed_counter = handled["suppressed_counter"]
                continue

        candidate = _build_candidate(
            diff_id=f"diff_{diff_counter + 1:04d}",
            pair=pair,
            lc=lc,
            rc=rc,
            llm=llm,
            evidence_items=evidence_items,
            ext_thr=ext_thr,
            match_thr=match_thr,
            diff_thr=diff_thr,
        )
        _apply_ocr_truncation_fragment_rule(candidate)
        _apply_issue_rules(
            candidate,
            left_map=left_map,
            right_map=right_map,
            parse_issues=parse_issues or [],
            truncation_flags=truncation_flags or {},
            truncation_repairs=truncation_repairs or {},
            orphan_presence_repairs=orphan_presence_repairs or {},
            evidence_subset_repairs=evidence_subset_repairs or {},
        )
        _apply_layer_postprocess(candidate)
        _apply_toc_mismatch_fallback(candidate, left_map, right_map)
        _finalize_result_layer(candidate)
        suppression = _postprocess_suppression(candidate, parent_cover_groups)
        if suppression:
            suppressed_counter += 1
            suppressed_diffs.append(_build_suppressed_diff_from_candidate(
                suppressed_id=f"suppressed_{suppressed_counter:04d}",
                candidate=candidate,
                suppressed_by=suppression["suppressed_by"],
                reason=suppression["reason"],
                details=suppression.get("details") or {},
            ))
            logger.info(
                "候选差异被规则抑制: %s (%s)",
                pair.pair_id,
                suppression["suppressed_by"],
            )
            continue

        diff_counter += 1
        diff_results.append(_to_diff_result(candidate))

    if include_suppressed:
        return diff_results, suppressed_diffs
    return diff_results


def _should_skip_llm_result(llm) -> bool:
    if not llm or not llm.is_different:
        return True
    return llm.diff_type in ("无差异", "未调用LLM", "未调用LLM（干跑）")


def _handle_rematch_result(
    *,
    rematch_result,
    pair,
    lc,
    rc,
    llm,
    evidence_items,
    diff_counter: int,
    suppressed_counter: int,
    diff_results: list,
    suppressed_diffs: list,
) -> dict:
    """根据 parse_anomaly_rematch 的状态决定 pair 走向。

    - verified_same_parse_anomaly: 进 suppressed_diffs，跳过主流程
    - unresolved_parse_anomaly:    直接产 parsing_issue 类 DiffResult，跳过 _build_candidate
    - 其他状态:                    暂不处理，让主流程继续

    返回 dict(consumed=bool, diff_counter=int, suppressed_counter=int)。
    """
    from pmod.processing.repairs.parse_anomaly_rematch import (
        REMATCH_STATUS_VERIFIED_SAME,
        REMATCH_STATUS_UNRESOLVED,
        get_rematch_status,
    )
    from pmod.models.schemas import DiffResult

    status = get_rematch_status(rematch_result)
    if status == REMATCH_STATUS_VERIFIED_SAME:
        suppressed_counter += 1
        suppressed_diffs.append(_build_suppressed_diff(
            suppressed_id=f"suppressed_{suppressed_counter:04d}",
            pair=pair,
            lc=lc,
            rc=rc,
            llm=llm,
            evidence_items=evidence_items,
            suppressed_by="parse_anomaly_rematch_verified",
            reason=_rematch_field(rematch_result, "reason") or "解析异常再匹配阶段判定为同段一致",
            details={"rematch": _plain(rematch_result)},
        ))
        return {"consumed": True, "diff_counter": diff_counter, "suppressed_counter": suppressed_counter}

    if status == REMATCH_STATUS_UNRESOLVED:
        diff_counter += 1
        category = _rematch_field(rematch_result, "category")
        reason = _rematch_field(rematch_result, "reason")
        nearby_pages = _rematch_field(rematch_result, "nearby_failure_pages") or []
        short_side = _rematch_field(rematch_result, "short_side")
        short_len = _rematch_field(rematch_result, "short_length") or 0
        long_len = _rematch_field(rematch_result, "long_length") or 0

        review_reasons = [
            "解析异常再匹配阶段判定为附件/表格 OCR 大段漏识，未纳入合同差异判断",
        ]
        if nearby_pages:
            page_text = "、".join(str(p) for p in nearby_pages)
            review_reasons.append(
                f"短侧附近第{page_text}页存在 OCR 失败页，进一步支持解析异常判断"
            )

        diff_type_label = {
            "attachment_title_only": "解析异常/附件OCR大段漏识",
        }.get(category or "", "解析异常/OCR大段漏识")

        left_text = lc.text if lc else ""
        right_text = rc.text if rc else ""
        left_pages = list(range(lc.page_start, lc.page_end + 1)) if lc else []
        right_pages = list(range(rc.page_start, rc.page_end + 1)) if rc else []

        diff_results.append(DiffResult(
            diff_id=f"diff_{diff_counter:04d}",
            pair_id=pair.pair_id,
            diff_type=diff_type_label,
            severity="low",
            summary=reason or "解析异常再匹配阶段判定为附件/表格 OCR 大段漏识。",
            details=[{
                "rematch_status": REMATCH_STATUS_UNRESOLVED,
                "category": category,
                "short_side": short_side,
                "short_length": short_len,
                "long_length": long_len,
                "nearby_failure_pages": list(nearby_pages),
            }],
            left_text=left_text,
            right_text=right_text,
            left_pages=left_pages,
            right_pages=right_pages,
            extraction_confidence=0.0,
            match_confidence=None,
            diff_confidence=0.0,
            presence_confidence=None,
            confidence_level="low",
            need_human_review=True,
            review_reasons=review_reasons,
            result_layer="parsing_issue",
        ))
        return {"consumed": True, "diff_counter": diff_counter, "suppressed_counter": suppressed_counter}

    # likely_same_needs_review / real_text_difference 暂不在 Step 1 范围
    return {"consumed": False, "diff_counter": diff_counter, "suppressed_counter": suppressed_counter}


def _rematch_field(rematch_result, name: str):
    if hasattr(rematch_result, name):
        return getattr(rematch_result, name)
    if isinstance(rematch_result, dict):
        return rematch_result.get(name)
    return None


def _plain(value):
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _clause_pages(clause) -> list[int]:
    if not clause:
        return []
    return list(range(clause.page_start, clause.page_end + 1))


def _build_suppressed_diff(
    *,
    suppressed_id: str,
    pair,
    lc,
    rc,
    llm,
    evidence_items,
    suppressed_by: str,
    reason: str,
    details: dict | None = None,
):
    from pmod.models.schemas import SuppressedDiff

    return SuppressedDiff(
        suppressed_id=suppressed_id,
        pair_id=pair.pair_id,
        left_clause_id=pair.left_clause_id,
        right_clause_id=pair.right_clause_id,
        suppressed_by=suppressed_by,
        reason=reason,
        source_layer="suppressed",
        diff_type=getattr(llm, "diff_type", "") or "",
        severity=getattr(llm, "severity", "") or "",
        left_pages=_clause_pages(lc),
        right_pages=_clause_pages(rc),
        left_text=(getattr(lc, "text", "") or "") if lc else "",
        right_text=(getattr(rc, "text", "") or "") if rc else "",
        match_confidence=round(pair.match_confidence, 4) if pair.match_confidence is not None else None,
        diff_confidence=round(getattr(llm, "diff_confidence", 0.0) or 0.0, 4) if llm else None,
        evidence=[_plain(item) for item in (evidence_items or [])],
        details=details or {},
    )


def _build_suppressed_diff_from_candidate(
    *,
    suppressed_id: str,
    candidate,
    suppressed_by: str,
    reason: str,
    details: dict | None = None,
):
    return _build_suppressed_diff(
        suppressed_id=suppressed_id,
        pair=candidate.pair,
        lc=candidate.lc,
        rc=candidate.rc,
        llm=candidate.llm,
        evidence_items=candidate.evidence_items,
        suppressed_by=suppressed_by,
        reason=reason,
        details={
            "final_diff_type": candidate.final_diff_type,
            "final_severity": candidate.final_severity,
            "final_summary": candidate.final_summary,
            "result_layer": candidate.result_layer,
            **(details or {}),
        },
    )


@dataclass
class DiffCandidate:
    diff_id: str
    pair: Any
    lc: Any
    rc: Any
    llm: Any
    evidence_items: list[Any]
    left_text: str
    right_text: str
    left_pages: list[int]
    right_pages: list[int]
    is_presence_type: bool
    extraction_conf: float
    match_conf: float | None
    diff_conf: float
    presence_conf: float | None
    confidence_level: str
    review_reasons: list[str] = field(default_factory=list)
    need_review: bool = False
    final_diff_type: str = ""
    final_severity: str = ""
    final_summary: str = ""
    key_field_conflict: bool = False
    result_layer: str = "review_item"


def _build_candidate(
    *,
    diff_id: str,
    pair,
    lc,
    rc,
    llm,
    evidence_items,
    ext_thr: float,
    match_thr: float,
    diff_thr: float,
) -> DiffCandidate:
    left_text = lc.text if lc else ""
    right_text = rc.text if rc else ""
    left_pages = list(range(lc.page_start, lc.page_end + 1)) if lc else []
    right_pages = list(range(rc.page_start, rc.page_end + 1)) if rc else []
    is_presence_type = pair.match_type in ("extra_in_right", "missing_in_right")

    extraction_conf = min(
        lc.confidence if lc and lc.confidence else 0.5,
        rc.confidence if rc and rc.confidence else 0.5,
    ) if (lc or rc) else 0.5
    diff_conf = llm.diff_confidence

    if is_presence_type:
        match_conf = None
        existing_clause = rc if pair.match_type == "extra_in_right" else lc
        presence_conf = existing_clause.confidence if existing_clause and existing_clause.confidence else 0.8
        overall = min(presence_conf, diff_conf)
    else:
        match_conf = pair.match_confidence
        presence_conf = None
        overall = min(extraction_conf, match_conf, diff_conf)

    if overall >= 0.90:
        conf_level = "high"
    elif overall >= 0.70:
        conf_level = "medium"
    else:
        conf_level = "low"

    review_reasons = []
    if extraction_conf < ext_thr and not is_presence_type:
        review_reasons.append(f"提取置信度低({extraction_conf:.2f})")
    if match_conf is not None and match_conf < match_thr:
        review_reasons.append(f"匹配置信度低({match_conf:.2f})")
    if diff_conf < diff_thr:
        review_reasons.append(f"判断置信度低({diff_conf:.2f})")

    if is_presence_type and not review_reasons:
        if pair.match_type == "extra_in_right":
            review_reasons.append("右侧存在新增内容，建议确认是否属于业务允许新增")
        else:
            review_reasons.append("左侧内容在右侧未找到对应内容，建议人工复核")
    elif llm.need_human_review and not review_reasons:
        review_reasons.append("LLM 建议人工复核")

    need_review = bool(review_reasons) or llm.need_human_review
    key_field_conflict = _has_reliable_key_field_conflict(evidence_items, pair, lc, rc)

    candidate = DiffCandidate(
        diff_id=diff_id,
        pair=pair,
        lc=lc,
        rc=rc,
        llm=llm,
        evidence_items=evidence_items,
        left_text=left_text,
        right_text=right_text,
        left_pages=left_pages,
        right_pages=right_pages,
        is_presence_type=is_presence_type,
        extraction_conf=extraction_conf,
        match_conf=match_conf,
        diff_conf=diff_conf,
        presence_conf=presence_conf,
        confidence_level=conf_level,
        review_reasons=review_reasons,
        need_review=need_review,
        final_diff_type=llm.diff_type,
        final_severity=llm.severity,
        final_summary=llm.summary,
        key_field_conflict=key_field_conflict,
    )
    candidate.result_layer = _classify_candidate(candidate)
    return candidate


def _classify_candidate(candidate: DiffCandidate) -> str:
    return _classify_result_layer(
        pair=candidate.pair,
        lc=candidate.lc,
        rc=candidate.rc,
        diff_type=candidate.final_diff_type,
        summary=candidate.final_summary,
        match_conf=candidate.match_conf,
        diff_conf=candidate.diff_conf,
        need_review=candidate.need_review,
        key_field_conflict=candidate.key_field_conflict,
    )


def _has_reliable_key_field_conflict(evidence_items, pair, lc, rc) -> bool:
    if not _has_key_field_conflict(evidence_items):
        return False
    if not _key_field_conflict_is_only_missing_value(evidence_items):
        return True
    return not _pair_looks_like_ocr_missing_value_context(pair, lc, rc)


def _key_field_conflict_is_only_missing_value(evidence_items) -> bool:
    saw_conflict = False
    for item in evidence_items or []:
        if not _has_key_field_conflict([item]):
            continue
        saw_conflict = True
        left = _evidence_value(item, "left_value")
        right = _evidence_value(item, "right_value")
        if not (_is_missing_value(left) or _is_missing_value(right)):
            return False
    return saw_conflict


def _pair_looks_like_ocr_missing_value_context(pair, lc, rc) -> bool:
    if not lc or not rc:
        return False
    left_text = (getattr(lc, "text", "") or "").strip()
    right_text = (getattr(rc, "text", "") or "").strip()
    if not left_text or not right_text:
        return False
    short_clause, long_clause = (lc, rc) if len(left_text) <= len(right_text) else (rc, lc)
    short_text = (getattr(short_clause, "text", "") or "").strip()
    long_text = (getattr(long_clause, "text", "") or "").strip()
    ratio = len(short_text) / max(len(long_text), 1)
    if not _is_ocr_clause_like(short_clause):
        return False
    if ratio >= 0.25:
        return False
    role = (getattr(short_clause, "block_role", None) or "").strip()
    long_role = (getattr(long_clause, "block_role", None) or "").strip()
    no = (getattr(short_clause, "clause_no", None) or "").strip()
    text_head = short_text[:120]
    attachment_like = (
        role in ("appendix_toc", "appendix_body", "table", "signature")
        or long_role in ("appendix_body", "table")
        or no.startswith(("附件", "附表"))
        or text_head.startswith(("附件", "附表"))
        or "附件" in text_head
        or "表" in text_head
    )
    return attachment_like


def _is_ocr_clause_like(clause) -> bool:
    source_blocks = list(getattr(clause, "source_blocks", []) or [])
    cid = getattr(clause, "clause_id", "") or ""
    source_blocks.append(cid)
    return any(("_ocr_" in bid) or ("_scl_" in bid) for bid in source_blocks if bid)


def _is_missing_value(value: str) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized in {"", "（未找到）", "(未找到)", "未找到", "none", "null", "nan"}


def _evidence_value(item, name: str) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, name, "") or ""
    if isinstance(item, dict):
        return item.get(name) or ""
    return ""


def _append_review_reason(candidate: DiffCandidate, reason: str) -> None:
    if reason not in candidate.review_reasons:
        candidate.review_reasons.append(reason)


def _detect_covered_parent_aligned_groups(pairs, left_map, right_map, evidence_map) -> dict[str, dict]:
    result: dict[str, dict] = {}
    result.update(_detect_covered_parent_aligned_groups_for_side(
        pairs=pairs,
        parent_side="right",
        parent_map=right_map,
        child_map=left_map,
        evidence_map=evidence_map or {},
    ))
    result.update(_detect_covered_parent_aligned_groups_for_side(
        pairs=pairs,
        parent_side="left",
        parent_map=left_map,
        child_map=right_map,
        evidence_map=evidence_map or {},
    ))
    return result


def _detect_orphan_table_fragments_covered_by_opposite_tables(
    pairs,
    left_map,
    right_map,
    evidence_map,
) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for pair in pairs:
        if pair.match_type not in ("extra_in_right", "missing_in_right"):
            continue
        if _has_key_field_conflict((evidence_map or {}).get(pair.pair_id, []) or []):
            continue

        orphan_side = "right" if pair.match_type == "extra_in_right" else "left"
        orphan_map = right_map if orphan_side == "right" else left_map
        opposite_map = left_map if orphan_side == "right" else right_map
        orphan_id = pair.right_clause_id if orphan_side == "right" else pair.left_clause_id
        orphan_clause = orphan_map.get(orphan_id or "")
        if not _is_orphan_table_fragment(orphan_clause):
            continue

        coverage = _find_opposite_table_coverage(orphan_clause, opposite_map)
        if coverage:
            result[pair.pair_id] = {
                "orphan_side": orphan_side,
                "orphan_clause_id": orphan_id,
                **coverage,
            }
    return result


def _is_orphan_table_fragment(clause) -> bool:
    if not clause:
        return False
    role = (getattr(clause, "block_role", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    if len(text) < 120:
        return False
    if role == "table":
        return True
    header_hits = sum(1 for marker in ("序号", "类别", "检查项目", "问题描述", "罚款金额", "备注") if marker in text[:200])
    return header_hits >= 3


def _find_opposite_table_coverage(orphan_clause, opposite_map) -> dict | None:
    orphan_text = getattr(orphan_clause, "text", "") or ""
    orphan_anchors = _table_fragment_anchors(orphan_text)
    if len(orphan_anchors) < 12:
        return None

    best: dict | None = None
    orphan_page = getattr(orphan_clause, "page_start", 0) or 0
    for candidate in opposite_map.values():
        if not _is_large_table_like_clause(candidate):
            continue
        cand_text = getattr(candidate, "text", "") or ""
        cand_norm = _compact_for_table_anchor(cand_text)
        if not cand_norm:
            continue
        hits = sum(1 for anchor in orphan_anchors if anchor in cand_norm)
        denominator = min(len(orphan_anchors), 80)
        coverage_ratio = hits / max(denominator, 1)
        if hits < 16 or coverage_ratio < 0.55:
            continue
        cand_start = getattr(candidate, "page_start", None)
        cand_end = getattr(candidate, "page_end", None)
        page_distance = _page_distance(orphan_page, cand_start, cand_end)
        score = (coverage_ratio, hits, -page_distance)
        if not best or score > best["score"]:
            best = {
                "score": score,
                "opposite_clause_id": getattr(candidate, "clause_id", None),
                "opposite_clause_no": getattr(candidate, "clause_no", None),
                "opposite_pages": _clause_pages(candidate),
                "opposite_block_role": getattr(candidate, "block_role", None),
                "anchor_count": len(orphan_anchors),
                "matched_anchor_count": hits,
                "coverage_ratio": round(coverage_ratio, 4),
                "page_distance": page_distance,
                "sample_anchors": orphan_anchors[:12],
            }
    if not best:
        return None
    best.pop("score", None)
    return best


def _is_large_table_like_clause(clause) -> bool:
    if not clause:
        return False
    role = (getattr(clause, "block_role", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    if len(text) < 500:
        return False
    if role == "table":
        return True
    table_markers = sum(1 for marker in ("序号", "类别", "检查项目", "问题描述", "罚款金额", "工程量清单") if marker in text[:800])
    return table_markers >= 3


def _table_fragment_anchors(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*OCR表格[^\]]*\]", " ", text or "")
    raw_values = []
    raw_values.extend(re.findall(r"\d+(?:-\d+)?(?:\.\d+)?(?:元|人/次|次|%|公里|口|U|寸)?", text))
    raw_values.extend(re.findall(r"[\u4e00-\u9fffA-Za-z0-9\-]{4,}", text))
    stopwords = {
        "序号", "类别", "检查项目", "问题描述", "罚款金额", "备注",
        "工程量清单", "OCR表格", "table", "附件",
    }
    anchors: list[str] = []
    seen = set()
    for value in raw_values:
        anchor = _compact_for_table_anchor(value)
        if len(anchor) < 3 or anchor in stopwords or anchor in seen:
            continue
        seen.add(anchor)
        anchors.append(anchor)
    return anchors


def _compact_for_table_anchor(text: str) -> str:
    from pmod.utils.text_utils import normalize_for_compare

    return re.sub(r"\s+", "", normalize_for_compare(text or ""))


def _page_distance(page: int, start: int | None, end: int | None) -> int:
    if not page or not start:
        return 999
    end = end or start
    if start <= page <= end:
        return 0
    return min(abs(page - start), abs(page - end))


def _detect_covered_parent_aligned_groups_for_side(
    *,
    pairs,
    parent_side: str,
    parent_map,
    child_map,
    evidence_map,
) -> dict[str, dict]:
    parent_attr = "right_clause_id" if parent_side == "right" else "left_clause_id"
    child_attr = "left_clause_id" if parent_side == "right" else "right_clause_id"
    child_side = "left" if parent_side == "right" else "right"

    covered_groups: dict[str, list] = defaultdict(list)
    all_pairs_by_parent: dict[str, list] = defaultdict(list)
    for pair in pairs:
        parent_id = getattr(pair, parent_attr, None)
        child_id = getattr(pair, child_attr, None)
        if not parent_id or not child_id:
            continue
        child_clause = child_map.get(child_id)
        if _is_structure_title_clause(child_clause):
            continue
        all_pairs_by_parent[parent_id].append(pair)
        if pair.match_type == "covered_by_parent":
            covered_groups[parent_id].append(pair)

    result: dict[str, dict] = {}
    for parent_id, covered_pairs in covered_groups.items():
        if len(covered_pairs) < 2:
            continue
        parent_clause = parent_map.get(parent_id)
        if not parent_clause:
            continue

        context_pairs = _covered_parent_alignment_context_pairs(
            all_pairs_by_parent.get(parent_id, []),
            parent_clause,
            child_map,
            child_attr,
        )
        if len(context_pairs) < len(covered_pairs):
            context_pairs = covered_pairs

        if any(_has_key_field_conflict((evidence_map or {}).get(p.pair_id, []) or []) for p in context_pairs):
            continue

        child_clauses = [
            child_map.get(getattr(pair, child_attr, None) or "")
            for pair in context_pairs
        ]
        child_clauses = [c for c in child_clauses if c]
        if len(child_clauses) < 2:
            continue

        ordered_children = sorted(child_clauses, key=lambda c: (c.page_start, c.clause_id))
        concat_child = "\n".join((c.text or "") for c in ordered_children)
        parent_text = getattr(parent_clause, "text", "") or ""

        from pmod.utils.text_utils import normalize_for_compare, similarity

        child_norm = normalize_for_compare(concat_child)
        parent_norm = normalize_for_compare(parent_text)
        if not child_norm or not parent_norm:
            continue

        ratio = len(parent_norm) / max(len(child_norm), 1)
        if ratio < 0.70:
            continue

        sim = 1.0 if child_norm == parent_norm else similarity(concat_child, parent_text)
        if child_norm != parent_norm and sim < 0.95:
            continue

        method = "exact" if child_norm == parent_norm else "similarity_ge_0.95"
        group_info = {
            "parent_side": parent_side,
            "parent_clause_id": parent_id,
            "parent_clause_no": getattr(parent_clause, "clause_no", None),
            "parent_page": getattr(parent_clause, "page_start", None),
            "child_side": child_side,
            "child_pair_ids": [p.pair_id for p in covered_pairs],
            "child_clause_ids": [getattr(p, child_attr, None) for p in covered_pairs],
            "child_clause_nos": [
                getattr(child_map.get(getattr(p, child_attr, None) or ""), "clause_no", None)
                for p in covered_pairs
            ],
            "context_pair_ids": [p.pair_id for p in context_pairs],
            "context_clause_ids": [getattr(p, child_attr, None) for p in context_pairs],
            "context_clause_nos": [
                getattr(child_map.get(getattr(p, child_attr, None) or ""), "clause_no", None)
                for p in context_pairs
            ],
            "concat_child_length": len(child_norm),
            "parent_length": len(parent_norm),
            "length_ratio": round(ratio, 4),
            "similarity": round(sim, 4),
            "method": method,
        }
        for pair in covered_pairs:
            result[pair.pair_id] = group_info

    return result


def _covered_parent_alignment_context_pairs(pairs, parent_clause, child_map, child_attr: str) -> list:
    context_pairs = []
    for pair in pairs:
        child_clause = child_map.get(getattr(pair, child_attr, None) or "")
        if not child_clause:
            continue
        if _is_structure_title_clause(child_clause):
            continue
        if pair.match_type == "covered_by_parent" or _child_text_present_in_parent_text(child_clause, parent_clause):
            context_pairs.append(pair)
    return sorted(
        context_pairs,
        key=lambda p: (
            getattr(child_map.get(getattr(p, child_attr, None) or ""), "page_start", 0),
            getattr(child_map.get(getattr(p, child_attr, None) or ""), "clause_id", ""),
            p.pair_id,
        )
    )


def _is_structure_title_clause(clause) -> bool:
    if not clause:
        return False
    no = (getattr(clause, "clause_no", None) or "").strip()
    text = (getattr(clause, "text", "") or "").strip()
    normalized = "".join(text.split())
    if re.fullmatch(r"第[一二三四五六七八九十百]+部分", no):
        return True
    if len(normalized) <= 40 and re.match(r"^第[一二三四五六七八九十百]+部分", normalized):
        return True
    return False


def _child_text_present_in_parent_text(child_clause, parent_clause) -> bool:
    if not child_clause or not parent_clause:
        return False
    child_text = _strip_leading_clause_no(getattr(child_clause, "text", "") or "")
    parent_text = getattr(parent_clause, "text", "") or ""
    if len(child_text.strip()) < 12:
        return False

    from pmod.utils.text_utils import normalize_for_compare, similarity

    child_norm = normalize_for_compare(child_text)
    parent_norm = normalize_for_compare(parent_text)
    if not child_norm or not parent_norm:
        return False
    if child_norm in parent_norm:
        return True
    probe = child_norm[:max(24, min(len(child_norm), 100))]
    if len(probe) >= 24 and probe in parent_norm:
        return True
    return len(child_norm) >= 60 and similarity(child_norm[:240], parent_norm[:600]) >= 0.88


def _postprocess_suppression(candidate: DiffCandidate, parent_cover_groups: dict[str, dict]) -> dict | None:
    if candidate.key_field_conflict:
        return None
    if _is_number_only_text_identical(candidate):
        return {
            "suppressed_by": "number_only_text_identical",
            "reason": "两侧正文归一化后一致，仅条款编号或编号格式不同，不作为合同差异输出",
            "details": {
                "left_clause_no": getattr(candidate.lc, "clause_no", None),
                "right_clause_no": getattr(candidate.rc, "clause_no", None),
            },
        }
    parent_group = parent_cover_groups.get(candidate.pair.pair_id)
    if parent_group and _is_parent_group_cover_noise(candidate, parent_group):
        return {
            "suppressed_by": "parent_group_covered",
            "reason": "一侧子条款正文已被对侧父/合并条款完整覆盖，且该父/合并条款已有归并诊断记录，不作为用户可见差异输出",
            "details": parent_group,
        }
    return None


def _is_number_only_text_identical(candidate: DiffCandidate) -> bool:
    if not candidate.lc or not candidate.rc:
        return False
    if candidate.final_diff_type != "非实质差异":
        return False
    if candidate.result_layer not in ("confirmed_diff", "review_item"):
        return False
    if not _mentions_number_only_difference(candidate):
        return False
    left_body = _strip_leading_clause_no(candidate.left_text)
    right_body = _strip_leading_clause_no(candidate.right_text)
    if len(left_body) < 12 or len(right_body) < 12:
        return False

    from pmod.utils.text_utils import normalize_for_compare, similarity

    left_norm = normalize_for_compare(left_body)
    right_norm = normalize_for_compare(right_body)
    if not left_norm or not right_norm:
        return False
    return left_norm == right_norm or similarity(left_body, right_body) >= 0.98


def _mentions_number_only_difference(candidate: DiffCandidate) -> bool:
    text = " ".join(
        str(item or "")
        for item in (
            candidate.final_diff_type,
            candidate.final_summary,
            _plain(candidate.llm.details),
        )
    )
    return "编号" in text and not any(
        marker in text for marker in ("金额", "日期", "比例", "税率", "期限", "主体", "合同编号")
    )


_LEADING_CLAUSE_NO_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百\d]+(?:部分|条)"
    r"|附件[一二三四五六七八九十\d]+(?:[-－]\d+)?"
    r"|[一二三四五六七八九十百]+[、．.]"
    r"|\d{1,3}(?:\.\d{1,3}){0,3}[\.、]?"
    r"|[（(]\d{1,3}[）)]"
    r")\s*"
)


def _strip_leading_clause_no(text: str) -> str:
    return _LEADING_CLAUSE_NO_RE.sub("", text or "", count=1).strip()


def _detect_parent_group_cover_pairs(pairs, left_map, right_map) -> dict[str, dict]:
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for pair in pairs:
        if pair.left_clause_id and pair.right_clause_id:
            groups[("left", pair.left_clause_id)].append(pair)
            groups[("right", pair.right_clause_id)].append(pair)

    covered: dict[str, dict] = {}
    for (parent_side, parent_id), group in groups.items():
        if len(group) < 2:
            continue
        parent_clause = (left_map if parent_side == "left" else right_map).get(parent_id)
        if not parent_clause:
            continue
        child_side = "right" if parent_side == "left" else "left"
        child_map = right_map if child_side == "right" else left_map
        covered_pairs = [p for p in group if p.match_type == "covered_by_parent"]
        if not covered_pairs:
            continue
        for pair in group:
            if pair.match_type == "covered_by_parent":
                continue
            child_id = pair.right_clause_id if child_side == "right" else pair.left_clause_id
            child_clause = child_map.get(child_id or "")
            if not _child_clause_covered_by_parent_text(child_clause, parent_clause):
                continue
            covered[pair.pair_id] = {
                "parent_side": parent_side,
                "parent_clause_id": parent_id,
                "child_side": child_side,
                "child_clause_id": child_id,
                "group_pair_ids": [p.pair_id for p in group],
                "covered_by_parent_pair_ids": [p.pair_id for p in covered_pairs],
            }
    return covered


def _child_clause_covered_by_parent_text(child_clause, parent_clause) -> bool:
    if not child_clause or not parent_clause:
        return False
    child_text = _strip_leading_clause_no(getattr(child_clause, "text", "") or "")
    parent_text = getattr(parent_clause, "text", "") or ""
    if len(child_text.strip()) < 20:
        return False

    from pmod.utils.text_utils import normalize_for_compare, similarity

    child_norm = normalize_for_compare(child_text)
    parent_norm = normalize_for_compare(parent_text)
    if not child_norm or not parent_norm:
        return False
    if child_norm in parent_norm:
        return True
    probe = child_norm[:max(30, min(len(child_norm), 120))]
    if len(probe) >= 30 and probe in parent_norm:
        return True
    return similarity(child_norm[:300], parent_norm[:600]) >= 0.90


def _is_parent_group_cover_noise(candidate: DiffCandidate, parent_group: dict) -> bool:
    if not candidate.lc or not candidate.rc:
        return False
    if candidate.result_layer != "review_item":
        return False
    if candidate.final_severity == "high":
        return False
    if candidate.final_diff_type not in ("非实质差异", "已被父条款覆盖，需复核"):
        suspicious = f"{candidate.final_diff_type} {candidate.final_summary}"
        if not any(marker in suspicious for marker in ("父条款", "合并条款", "匹配", "复核")):
            return False
    child_clause = candidate.lc if parent_group.get("child_side") == "left" else candidate.rc
    parent_clause = candidate.rc if parent_group.get("parent_side") == "right" else candidate.lc
    return _child_clause_covered_by_parent_text(child_clause, parent_clause)


def _apply_ocr_truncation_fragment_rule(candidate: DiffCandidate) -> None:
    if candidate.key_field_conflict:
        return
    if not _looks_like_ocr_truncation_issue(
        pair=candidate.pair,
        lc=candidate.lc,
        rc=candidate.rc,
        diff_type=candidate.final_diff_type,
        left_text=candidate.left_text,
        right_text=candidate.right_text,
    ):
        return
    candidate.final_diff_type = "OCR文本不完整，需人工复核"
    candidate.final_severity = "medium" if candidate.final_severity == "high" else candidate.final_severity
    candidate.final_summary = (
        "一侧文本疑似为扫描/OCR截断后的可见片段，不能据此判定真实新增、缺失或实质变化，"
        "建议人工核查原PDF可见文字。"
    )
    _append_review_reason(candidate, "扫描件/OCR文本疑似不完整，不能直接判定真实内容差异")
    candidate.need_review = True
    if candidate.result_layer != "merged_item":
        candidate.result_layer = "review_item"


def _apply_issue_rules(
    candidate: DiffCandidate,
    *,
    left_map,
    right_map,
    parse_issues: list[dict],
    truncation_flags: dict,
    truncation_repairs: dict,
    orphan_presence_repairs: dict,
    evidence_subset_repairs: dict,
) -> None:
    pair = candidate.pair
    lc = candidate.lc
    rc = candidate.rc

    attachment_parse_issue = _looks_like_attachment_parse_issue(pair, lc, rc, left_map, right_map, parse_issues)
    signature_info_issue = _looks_like_signature_info_issue(pair, lc, rc)
    truncation_issue = _looks_like_truncation_issue(pair, lc, rc, truncation_flags, truncation_repairs)
    repair_parse_issue = _looks_like_truncation_repair_issue(pair, truncation_repairs)
    orphan_presence_issue = _looks_like_orphan_presence_issue(pair, orphan_presence_repairs)
    evidence_subset_issue = _looks_like_evidence_subset_issue(pair, evidence_subset_repairs)

    if evidence_subset_issue:
        candidate.final_diff_type = "系统解析异常/关键字段OCR漏抽核验"
        candidate.final_severity = "low"
        candidate.final_summary = evidence_subset_issue
        _append_review_reason(candidate, "关键字段疑似OCR漏抽，已做原图局部核验，未纳入确认差异")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif candidate.key_field_conflict:
        candidate.final_diff_type = _key_field_diff_type(candidate.evidence_items, candidate.final_diff_type)
        candidate.final_severity = "high" if _has_high_sensitivity_field(candidate.evidence_items) else "medium"
        candidate.final_summary = _key_field_summary(candidate.evidence_items, candidate.final_summary)
        _append_review_reason(candidate, "关键字段存在明确差异，不能按OCR/匹配问题降级")
        candidate.need_review = bool(candidate.review_reasons) or candidate.llm.need_human_review
        candidate.result_layer = "confirmed_diff"
    elif truncation_issue:
        candidate.final_diff_type = "系统解析异常/OCR截断"
        candidate.final_severity = "low"
        candidate.final_summary = truncation_issue
        _append_review_reason(candidate, "OCR文本疑似页底/跨页截断，未纳入合同差异判断")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif repair_parse_issue:
        candidate.final_diff_type = "系统解析异常/局部区域不可读"
        candidate.final_severity = "low"
        candidate.final_summary = repair_parse_issue
        _append_review_reason(candidate, "OCR截断局部扩展后仍不可读，未纳入合同差异判断")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif orphan_presence_issue:
        candidate.final_diff_type = "系统解析异常/局部可见性核验"
        candidate.final_severity = "low"
        candidate.final_summary = orphan_presence_issue
        _append_review_reason(candidate, "落单缺失/新增已做对侧原图局部核验，未纳入确认差异")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif pair.match_type == "attachment_parse_issue_pair":
        candidate.final_diff_type = "解析异常/附件OCR不完整"
        candidate.final_severity = "medium"
        candidate.final_summary = (
            "同一附件在两侧均出现，但一侧仅识别到标题、签署或盖章信息，"
            "另一侧为较完整正文/表格；疑似扫描件附件OCR解析不完整，"
            "无法确认附件正文是否完整一致，需人工核查原PDF。"
        )
        _append_review_reason(candidate, "附件一侧仅识别到标题/盖章，不能按真实新增或缺失处理")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif attachment_parse_issue:
        candidate.final_diff_type = "解析异常/附件OCR不完整"
        candidate.final_severity = "medium"
        candidate.final_summary = attachment_parse_issue
        _append_review_reason(candidate, "附件页存在OCR失败或解析不完整，不能直接判定为真实缺失/新增")
        candidate.need_review = True
        candidate.result_layer = "parsing_issue"
    elif signature_info_issue:
        candidate.final_diff_type = "签署/盖章信息需复核"
        candidate.final_severity = "low"
        candidate.final_summary = signature_info_issue
        _append_review_reason(candidate, "签署/盖章信息不作为正文条款差异，需按原件复核")
        candidate.need_review = True
        candidate.result_layer = "review_item"


def _apply_layer_postprocess(candidate: DiffCandidate) -> None:
    if candidate.result_layer == "parsing_issue":
        candidate.final_severity = "low" if candidate.final_severity == "high" else candidate.final_severity
        if candidate.final_diff_type == "解析异常/附件OCR不完整":
            candidate.final_severity = "medium"
        elif candidate.final_diff_type == "系统解析异常/OCR截断":
            candidate.final_severity = "low"
        elif candidate.pair.match_type == "extra_in_right":
            candidate.final_diff_type = "解析异常/疑似未匹配"
        elif candidate.pair.match_type == "missing_in_right":
            candidate.final_diff_type = "解析异常/疑似未匹配"
        _append_review_reason(candidate, "解析异常或结构标题项，不作为确认合同差异")
        candidate.need_review = True
    elif candidate.result_layer == "merged_item":
        candidate.final_severity = "low" if candidate.final_severity == "high" else candidate.final_severity
        _append_review_reason(candidate, "系统已归并或重新配对，建议抽查确认匹配关系")
        candidate.need_review = False
    elif candidate.result_layer == "review_item":
        candidate.final_severity = "medium" if candidate.final_severity == "high" else candidate.final_severity
        if candidate.is_presence_type:
            if candidate.final_diff_type == "签署/盖章信息需复核":
                candidate.final_severity = "low"
            elif candidate.pair.match_type == "extra_in_right":
                candidate.final_diff_type = "未匹配新增项，需复核"
            else:
                candidate.final_diff_type = "未匹配缺失项，需复核"
        _append_review_reason(candidate, "未进入确认差异清单，需人工复核原文或匹配关系")
        candidate.need_review = True


def _apply_toc_mismatch_fallback(candidate: DiffCandidate, left_map, right_map) -> None:
    if candidate.final_diff_type not in ("实质变化", "缺失", "新增"):
        return
    from pmod.utils.text_utils import is_weak_clause_no

    def _has_meaningful_duplicate_no(clause, all_clauses_map) -> bool:
        if not clause:
            return False
        no = (clause.clause_no or "").strip()
        if not no:
            return False
        if is_weak_clause_no(no):
            return False
        count = sum(1 for c in all_clauses_map.values()
                    if (c.clause_no or "").strip() == no
                    and c.source_file == clause.source_file)
        return count > 1

    lc = candidate.lc
    rc = candidate.rc
    lc_dup = _has_meaningful_duplicate_no(lc, left_map)
    rc_dup = _has_meaningful_duplicate_no(rc, right_map)
    left_short = len((candidate.left_text or "").strip()) < 60
    right_short = len((candidate.right_text or "").strip()) < 60

    def _is_protected_from_toc_fallback() -> bool:
        if candidate.extraction_conf < 0.85 or (candidate.match_conf is not None and candidate.match_conf < 0.85):
            return False
        l_page = lc.page_start if lc else 0
        r_page = rc.page_start if rc else 0
        if abs(l_page - r_page) > 1:
            return False
        l_no = (lc.clause_no or "").strip() if lc else ""
        r_no = (rc.clause_no or "").strip() if rc else ""
        if l_no != r_no:
            return False
        l_role = getattr(lc, 'block_role', None) or ""
        r_role = getattr(rc, 'block_role', None) or ""
        if {l_role, r_role} == {"appendix_toc", "appendix_body"}:
            return False
        return True

    if (lc_dup or rc_dup) and (left_short or right_short) and not _is_protected_from_toc_fallback():
        candidate.final_diff_type = "疑似目录错配/签章遮挡导致OCR不完整"
        candidate.final_severity = "medium" if candidate.final_severity == "high" else candidate.final_severity
        candidate.final_summary = (
            "同名条款存在多个候选（可能含目录条目），"
            "且一侧OCR文本不完整，疑似匹配到目录条目或签章遮挡，需人工核查原件"
        )
        if "同名条款存在多个候选" not in " ".join(candidate.review_reasons):
            candidate.review_reasons.append("同名条款存在多个候选，可能匹配到目录条目")
        if "扫描件疑似受签章" not in " ".join(candidate.review_reasons):
            candidate.review_reasons.append("扫描件疑似受签章/公章遮挡，OCR文本不完整，建议核查原件")
        candidate.need_review = True
        candidate.result_layer = "review_item"


def _finalize_result_layer(candidate: DiffCandidate) -> None:
    candidate.result_layer = _classify_candidate(candidate)
    if candidate.key_field_conflict:
        candidate.result_layer = "confirmed_diff"
        candidate.final_severity = "high" if _has_high_sensitivity_field(candidate.evidence_items) else "medium"
    if (
        candidate.final_diff_type == "系统解析异常/OCR截断"
        or str(candidate.final_diff_type or "").startswith("系统解析异常/")
        or str(candidate.final_diff_type or "").startswith("解析异常/")
    ):
        candidate.result_layer = "parsing_issue"
        candidate.final_severity = "low"


def _to_diff_result(candidate: DiffCandidate):
    from pmod.models.schemas import DiffResult

    return DiffResult(
        diff_id=candidate.diff_id,
        pair_id=candidate.pair.pair_id,
        diff_type=candidate.final_diff_type,
        severity=candidate.final_severity,
        summary=candidate.final_summary,
        details=candidate.llm.details,
        left_text=candidate.left_text,
        right_text=candidate.right_text,
        left_pages=candidate.left_pages,
        right_pages=candidate.right_pages,
        extraction_confidence=round(candidate.extraction_conf, 4),
        match_confidence=round(candidate.match_conf, 4) if candidate.match_conf is not None else None,
        diff_confidence=round(candidate.diff_conf, 4),
        presence_confidence=round(candidate.presence_conf, 4) if candidate.presence_conf is not None else None,
        confidence_level=candidate.confidence_level,
        need_human_review=candidate.need_review,
        review_reasons=candidate.review_reasons,
        result_layer=candidate.result_layer,
    )

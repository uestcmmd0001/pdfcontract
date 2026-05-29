from __future__ import annotations
"""匹配质量诊断 — 生成 match_diagnostics.json，用于复杂合同匹配质量分析。"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.utils.text_utils import similarity

logger = logging.getLogger("pdf_compare")

_LOW_CONFIDENCE_THRESHOLD = 0.75
_MAX_LOW_CONF_EXAMPLES = 20
_MAX_EXTRA_MISSING_EXAMPLES = 30
_TEXT_PREVIEW_LEN = 120
_KNOWN_STATS_KEYS = {
    "__context_stats__",
    "__merge_stats__",
    "__weak_local_stats__",
    "__appendix_local_stats__",
    "__covered_by_parent_stats__",
    "__local_same_no_stats__",
    "__contained_by_matched_stats__",
    "__child_parent_cover_stats__",
    "__structure_title_stats__",
    "__mirror_repair_stats__",
    "__duplicate_unmatched_stats__",
    "__matched_duplicate_stats__",
    "__attachment_issue_stats__",
}


def _suspected_reason(pair: MatchedPair, lc: Optional[ClauseBlock], rc: Optional[ClauseBlock]) -> str:
    """推断低置信或新增/缺失的可能原因。"""
    if pair.match_type in ("extra_in_right", "missing_in_right"):
        clause = rc if pair.match_type == "extra_in_right" else lc
        if clause is None:
            return "extra_or_missing"
        text = clause.text or ""
        no = clause.clause_no or ""
        if no.startswith("附件"):
            return "possible_attachment_split"
        if any(kw in text for kw in ["序号", "单价", "数量", "合计", "小计", "工程量"]):
            return "possible_table_fragment"
        if len(text) < 30:
            return "possible_continuation_child"
        return "extra_or_missing"

    if pair.match_type == "low_confidence":
        if lc and rc:
            l_no = lc.clause_no or ""
            r_no = rc.clause_no or ""
            if l_no and r_no and l_no != r_no:
                return "clause_no_mismatch"
            l_title = lc.title or ""
            r_title = rc.title or ""
            if l_title and r_title and similarity(l_title, r_title) < 0.5:
                return "title_mismatch"
        return "low_similarity"

    # 普通匹配但分数低
    if lc and rc:
        l_no = lc.clause_no or ""
        r_no = rc.clause_no or ""
        if l_no and r_no and l_no != r_no:
            return "clause_no_mismatch"
    return "low_similarity"


def build_match_diagnostics(
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
) -> dict:
    """
    生成匹配质量诊断报告。

    Returns:
        诊断报告字典，可直接序列化为 JSON
    """
    total = len(pairs)
    matched = [p for p in pairs if p.match_type not in ("extra_in_right", "missing_in_right")]
    extra = [p for p in pairs if p.match_type == "extra_in_right"]
    missing = [p for p in pairs if p.match_type == "missing_in_right"]
    low_conf = [p for p in matched if p.match_confidence < _LOW_CONFIDENCE_THRESHOLD]

    # match_type 分布
    type_counter = Counter(p.match_type for p in pairs)

    # match_score 分布（只统计已匹配的）
    scores = [p.match_score for p in matched]
    score_dist = {
        ">=0.90": sum(1 for s in scores if s >= 0.90),
        "0.75-0.90": sum(1 for s in scores if 0.75 <= s < 0.90),
        "0.60-0.75": sum(1 for s in scores if 0.60 <= s < 0.75),
        "<0.60": sum(1 for s in scores if s < 0.60),
    }

    # clause_no 重复分布（左侧）
    left_no_counter: Counter = Counter()
    for p in pairs:
        lc = left_map.get(p.left_clause_id or "")
        if lc and lc.clause_no:
            left_no_counter[lc.clause_no] += 1
    duplicate_clause_nos = {no: cnt for no, cnt in left_no_counter.items() if cnt > 1}

    # extra/missing 的 clause_no 分布
    extra_clause_nos = []
    for p in extra:
        rc = right_map.get(p.right_clause_id or "")
        if rc:
            extra_clause_nos.append(rc.clause_no or "(无编号)")

    missing_clause_nos = []
    for p in missing:
        lc = left_map.get(p.left_clause_id or "")
        if lc:
            missing_clause_nos.append(lc.clause_no or "(无编号)")

    # 低置信样本
    low_conf_examples = []
    for p in sorted(low_conf, key=lambda x: x.match_score)[:_MAX_LOW_CONF_EXAMPLES]:
        lc = left_map.get(p.left_clause_id or "")
        rc = right_map.get(p.right_clause_id or "")
        low_conf_examples.append({
            "pair_id": p.pair_id,
            "match_type": p.match_type,
            "match_score": round(p.match_score, 4),
            "match_confidence": round(p.match_confidence, 4),
            "left_clause_id": p.left_clause_id,
            "right_clause_id": p.right_clause_id,
            "left_clause_no": lc.clause_no if lc else None,
            "right_clause_no": rc.clause_no if rc else None,
            "left_title": lc.title if lc else None,
            "right_title": rc.title if rc else None,
            "left_page_start": lc.page_start if lc else None,
            "left_page_end": lc.page_end if lc else None,
            "right_page_start": rc.page_start if rc else None,
            "right_page_end": rc.page_end if rc else None,
            "left_text_preview": (lc.text or "")[:_TEXT_PREVIEW_LEN] if lc else None,
            "right_text_preview": (rc.text or "")[:_TEXT_PREVIEW_LEN] if rc else None,
            "suspected_reason": _suspected_reason(p, lc, rc),
        })

    # 新增/缺失样本
    extra_missing_examples = []
    for p in (extra + missing)[:_MAX_EXTRA_MISSING_EXAMPLES]:
        lc = left_map.get(p.left_clause_id or "")
        rc = right_map.get(p.right_clause_id or "")
        clause = rc if p.match_type == "extra_in_right" else lc
        extra_missing_examples.append({
            "pair_id": p.pair_id,
            "match_type": p.match_type,
            "clause_id": clause.clause_id if clause else None,
            "clause_no": clause.clause_no if clause else None,
            "title": clause.title if clause else None,
            "page_start": clause.page_start if clause else None,
            "page_end": clause.page_end if clause else None,
            "text_preview": (clause.text or "")[:_TEXT_PREVIEW_LEN] if clause else None,
            "suspected_reason": _suspected_reason(p, lc, rc),
        })

    return {
        "summary": {
            "total_pairs": total,
            "matched_count": len(matched),
            "extra_in_right_count": len(extra),
            "missing_in_right_count": len(missing),
            "low_confidence_count": len(low_conf),
            "low_confidence_threshold": _LOW_CONFIDENCE_THRESHOLD,
        },
        "match_type_distribution": dict(type_counter.most_common()),
        "match_score_distribution": score_dist,
        "duplicate_clause_nos": duplicate_clause_nos,
        "extra_clause_nos": extra_clause_nos,
        "missing_clause_nos": missing_clause_nos,
        "low_confidence_examples": low_conf_examples,
        "extra_missing_examples": extra_missing_examples,
    }


def save_match_diagnostics(
    run_dir: str | Path,
    pairs: list[MatchedPair],
    left_map: dict[str, ClauseBlock],
    right_map: dict[str, ClauseBlock],
    resolution_examples: Optional[list[dict]] = None,
) -> Path:
    """生成并保存 match_diagnostics.json，返回文件路径。"""
    diag = build_match_diagnostics(pairs, left_map, right_map)

    # 分离上下文诊断、各轮修复统计和重复候选解析。
    stats_bucket, real_resolution = _split_stats_and_resolution_examples(resolution_examples or [])
    ctx_stats = stats_bucket.get("__context_stats__", {})
    merge_stats = stats_bucket.get("__merge_stats__", {})
    appendix_local_stats = stats_bucket.get("__appendix_local_stats__", {})
    covered_stats = stats_bucket.get("__covered_by_parent_stats__", {})
    mirror_stats = stats_bucket.get("__mirror_repair_stats__", {})

    diag["duplicate_clause_resolution_examples"] = real_resolution

    # 父子粒度归并诊断
    diag["parent_children_merge"] = {
        "parent_children_merged_count": merge_stats.get("merged_count", 0),
        "examples": merge_stats.get("examples", []),
        "covered_by_parent_count": covered_stats.get("covered_count", 0),
        "covered_missing_count": covered_stats.get("missing_covered", 0),
        "covered_extra_count": covered_stats.get("extra_covered", 0),
        "covered_by_parent_examples": covered_stats.get("examples", []),
        "mirror_repaired_count": mirror_stats.get("repaired_count", 0),
        "mirror_repair_examples": mirror_stats.get("examples", []),
        "appendix_local_matched_count": appendix_local_stats.get("matched_count", 0),
        "appendix_local_examples": appendix_local_stats.get("examples", []),
    }

    # P1A-3 弱编号上下文约束诊断
    diag["weak_context_diagnostics"] = {
        # 候选对级别（每次 _score_pair_detailed 调用都计数）
        "candidate_weak_context_checked_count": ctx_stats.get("candidate_checked", 0),
        "candidate_weak_context_boosted_count": ctx_stats.get("candidate_boosted", 0),
        "candidate_weak_context_downgraded_count": ctx_stats.get("candidate_downgraded", 0),
        "candidate_role_mismatch_count": ctx_stats.get("candidate_role_mismatch", 0),
        # final-pair 级别（最终选中的匹配对）
        "final_pair_boosted_count": sum(
            1 for ex in ctx_stats.get("examples", []) if ex.get("reason") == "weak_context_boosted"
        ),
        "final_pair_downgraded_count": sum(
            1 for ex in ctx_stats.get("examples", []) if ex.get("reason") == "weak_context_downgraded"
        ),
        "final_pair_role_mismatch_count": len(ctx_stats.get("role_mismatch_examples", [])),
        # 被拒绝的条款（降分后低于阈值）
        "rejected_count": ctx_stats.get("rejected", 0),
        # 详细示例
        "final_affected_pair_examples": ctx_stats.get("examples", []),
        "rejected_examples": ctx_stats.get("rejected_examples", []),
        "role_mismatch_examples": ctx_stats.get("role_mismatch_examples", []),
    }

    out_path = Path(run_dir) / "intermediate" / "match_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(diag, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    s = diag["summary"]
    wcd = diag["weak_context_diagnostics"]
    logger.info(
        f"匹配诊断: 共{s['total_pairs']}对 | "
        f"匹配={s['matched_count']} 新增={s['extra_in_right_count']} "
        f"缺失={s['missing_in_right_count']} 低置信={s['low_confidence_count']}"
    )
    if real_resolution:
        logger.info(f"重复候选重解析: {len(real_resolution)} 处")
    pc = diag["parent_children_merge"]
    if pc["parent_children_merged_count"]:
        logger.info(f"父子粒度归并: {pc['parent_children_merged_count']} 组")
    if pc["covered_by_parent_count"]:
        logger.info(
            f"父块覆盖修复: {pc['covered_by_parent_count']} 条 "
            f"(missing={pc['covered_missing_count']} extra={pc['covered_extra_count']})"
        )
    if pc["mirror_repaired_count"]:
        logger.info(f"镜像缺失/新增配对修复: {pc['mirror_repaired_count']} 对")
    if pc["appendix_local_matched_count"]:
        logger.info(f"附件内局部匹配: {pc['appendix_local_matched_count']} 对")
    wcd = diag["weak_context_diagnostics"]
    if wcd["candidate_weak_context_downgraded_count"] or wcd["candidate_weak_context_boosted_count"]:
        logger.info(
            f"弱编号上下文约束(候选对级): 降分={wcd['candidate_weak_context_downgraded_count']} "
            f"升分={wcd['candidate_weak_context_boosted_count']} "
            f"拒绝={wcd['rejected_count']}"
        )
        logger.info(
            f"弱编号上下文约束(最终匹配对): 升分={wcd['final_pair_boosted_count']} "
            f"降分={wcd['final_pair_downgraded_count']} "
            f"role_mismatch={wcd['final_pair_role_mismatch_count']}"
        )
    top_types = list(diag["match_type_distribution"].items())[:5]
    logger.info(f"match_type 分布(前5): {top_types}")
    logger.info(f"match_diagnostics.json 已保存: {out_path}")

    return out_path


def _split_stats_and_resolution_examples(items: list[dict]) -> tuple[dict, list[dict]]:
    """Separate legacy stats entries from real duplicate-resolution examples."""
    stats_bucket = {}
    real_resolution = []
    for item in items:
        if len(item) == 1:
            key = next(iter(item))
            if key in _KNOWN_STATS_KEYS:
                stats_bucket[key] = item[key]
                continue
        real_resolution.append(item)
    return stats_bucket, real_resolution

from __future__ import annotations
"""PDF 对比系统主入口。

用法：
  python3 -m pdf_compare.main \\
    --left a.pdf \\
    --right b.pdf \\
    --run-dir runs/test \\
    --config pdf_compare/config.yaml
"""

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

logger = logging.getLogger("pdf_compare")


def load_config(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning(f"配置文件加载失败，使用默认配置: {e}")
        return {}


def get_output_path(run_dir: str | Path, filename: str) -> Path:
    p = Path(run_dir) / "output" / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def main():
    parser = argparse.ArgumentParser(description="PDF 合同对比系统 P0")
    parser.add_argument("--left", required=True, help="左侧 PDF（基准）")
    parser.add_argument("--right", required=True, help="右侧 PDF（待核）")
    parser.add_argument("--run-dir", required=True, help="运行目录")
    parser.add_argument("--config", default="pdf_compare/config.yaml", help="配置文件路径")
    parser.add_argument("--dry-run", action="store_true", help="干跑模式，跳过 LLM 调用")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 初始化日志
    from pmod.utils.logger import setup_logger
    setup_logger(str(run_dir), name="pdf_compare")

    logger.info("=" * 60)
    logger.info("PDF 对比系统启动")
    logger.info(f"左侧: {args.left}")
    logger.info(f"右侧: {args.right}")
    logger.info(f"运行目录: {run_dir}")
    logger.info("=" * 60)

    config = load_config(args.config)
    proc = config.get("processing", {})
    models = config.get("models", {})

    # ── 步骤 1：页级识别 ──────────────────────────────────────────
    logger.info("步骤 1/8: 页级文件识别")
    from pmod.inspectors.pdf_page_inspector import inspect_pdf_by_page

    min_chars = int(proc.get("min_text_chars", 50))
    left_info = inspect_pdf_by_page(args.left, min_text_chars=min_chars)
    right_info = inspect_pdf_by_page(args.right, min_text_chars=min_chars)

    logger.info(f"左侧: {left_info['page_count']}页 pdf_type={left_info['pdf_type']}")
    logger.info(f"右侧: {right_info['page_count']}页 pdf_type={right_info['pdf_type']}")

    from pmod.exporters.json_exporter import save_intermediate
    save_intermediate(run_dir, "left_page_inspection.json", left_info)
    save_intermediate(run_dir, "right_page_inspection.json", right_info)

    # ── 步骤 2：内容获取（文本提取 + OCR） ───────────────────────
    logger.info("步骤 2/8: 内容获取")
    ocr_cfg = config.get("ocr", {})
    left_blocks, _left_ocr_clauses, _left_ocr_diag = _parse_pdf(
        args.left, left_info, "left", run_dir, proc, models, args.dry_run, ocr_cfg
    )
    right_blocks, _right_ocr_clauses, _right_ocr_diag = _parse_pdf(
        args.right, right_info, "right", run_dir, proc, models, args.dry_run, ocr_cfg
    )
    logger.info(f"左侧: {len(left_blocks)} 个文本块 + {len(_left_ocr_clauses)} 个OCR条款块")
    logger.info(f"右侧: {len(right_blocks)} 个文本块 + {len(_right_ocr_clauses)} 个OCR条款块")

    # ── 步骤 3：文本归一化 ────────────────────────────────────────
    logger.info("步骤 3/8: 文本归一化")
    from pmod.processing.normalizer import normalize_blocks

    left_blocks = normalize_blocks(left_blocks)
    right_blocks = normalize_blocks(right_blocks)

    save_intermediate(run_dir, "left_blocks.json", left_blocks)
    save_intermediate(run_dir, "right_blocks.json", right_blocks)

    # ── 步骤 4：条款块生成 ────────────────────────────────────────
    logger.info("步骤 4/8: 条款块生成")
    from pmod.processing.block_builder import build_clause_blocks

    left_clauses = build_clause_blocks(left_blocks)
    right_clauses = build_clause_blocks(right_blocks)

    # 合并结构化 OCR 直出的条款（扫描页已经是 ClauseBlock，文本页走 block_builder）
    left_clauses = left_clauses + _left_ocr_clauses
    right_clauses = right_clauses + _right_ocr_clauses
    # 按页码排序
    left_clauses.sort(key=lambda c: (c.page_start, c.clause_id))
    right_clauses.sort(key=lambda c: (c.page_start, c.clause_id))

    # ── 步骤 4.2：无编号续段吸收 ─────────────────────────────────
    from pmod.processing.continuation_absorber import absorb_continuations
    left_clauses, _left_absorbed = absorb_continuations(left_clauses)
    right_clauses, _right_absorbed = absorb_continuations(right_clauses)
    if _left_absorbed or _right_absorbed:
        logger.info(f"续段吸收: 左侧={len(_left_absorbed)} 右侧={len(_right_absorbed)}")

    # ── 步骤 4.3：附件跨页表格合并 ───────────────────────────────
    from pmod.processing.attachment_merger import merge_attachment_tables
    left_clauses, _left_attachment_merges = merge_attachment_tables(left_clauses)
    right_clauses, _right_attachment_merges = merge_attachment_tables(right_clauses)
    if _left_attachment_merges or _right_attachment_merges:
        logger.info(
            f"附件表格合并: 左侧={len(_left_attachment_merges)} "
            f"右侧={len(_right_attachment_merges)}"
        )

    # ── 步骤 4.4：解析失败块分离 ─────────────────────────────────
    # OCR 失败不是“新增条款”，不能进入 matcher；但也不能静默丢弃，
    # 后续会作为 parsing_issue 单独输出。
    left_clauses, _left_parse_issues = _split_parse_issue_clauses(left_clauses, "left")
    right_clauses, _right_parse_issues = _split_parse_issue_clauses(right_clauses, "right")
    _parse_issues = _merge_parse_issues(_left_parse_issues + _right_parse_issues)
    if _parse_issues:
        logger.info(
            "解析失败块分离: "
            f"左侧={sum(i['count'] for i in _left_parse_issues)} "
            f"右侧={sum(i['count'] for i in _right_parse_issues)} "
            f"合并后={len(_parse_issues)}"
        )
        save_intermediate(run_dir, "parse_issues.json", _parse_issues)

    _ensure_unique_clause_ids(left_clauses)
    _ensure_unique_clause_ids(right_clauses)

    logger.info(f"左侧: {len(left_clauses)} 个条款块，右侧: {len(right_clauses)} 个条款块")
    save_intermediate(run_dir, "left_clauses.json", left_clauses)
    save_intermediate(run_dir, "right_clauses.json", right_clauses)

    # ── 步骤 4.5：条款重建诊断 ───────────────────────────────────
    ocr_cfg = config.get("ocr", {})
    if ocr_cfg.get("enable_sequence_diagnostics", True):
        from pmod.processing.clause_sequence_diagnostics import (
            save_clause_reconstruction_diagnostics,
        )
        save_clause_reconstruction_diagnostics(
            run_dir, left_clauses, right_clauses,
            _left_ocr_diag, _right_ocr_diag,
            left_absorbed=_left_absorbed,
            right_absorbed=_right_absorbed,
            left_attachment_merges=_left_attachment_merges,
            right_attachment_merges=_right_attachment_merges,
        )

    # ── 步骤 5：块级匹配 ──────────────────────────────────────────
    logger.info("步骤 5/8: 块级匹配")
    from pmod.processing.matcher import match_clause_blocks

    match_threshold = float(proc.get("match_threshold", 0.65))
    high_conf = float(proc.get("high_confidence_threshold", 0.85))
    pairs, _resolution_examples = match_clause_blocks(left_clauses, right_clauses, match_threshold, high_conf)

    save_intermediate(run_dir, "matched_pairs.json", pairs)

    # ── 步骤 5.5：匹配质量诊断 ───────────────────────────────────
    from pmod.processing.match_diagnostics import save_match_diagnostics

    _left_map_diag = {c.clause_id: c for c in left_clauses}
    _right_map_diag = {c.clause_id: c for c in right_clauses}
    save_match_diagnostics(run_dir, pairs, _left_map_diag, _right_map_diag,
                           resolution_examples=_resolution_examples)

    # ── 步骤 6：证据抽取 ──────────────────────────────────────────
    logger.info("步骤 6/8: 字段证据抽取")
    from pmod.processing.evidence_builder import build_field_evidence

    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    evidence_map = build_field_evidence(pairs, left_map, right_map)

    evidence_serializable = {
        k: [asdict(e) for e in v] for k, v in evidence_map.items()
    }
    save_intermediate(run_dir, "evidence.json", evidence_serializable)

    # ── 步骤 6.5：OCR 截断疑似检测 ────────────────────────────────
    from pmod.processing.truncation_detector import detect_truncations

    truncation_flags = detect_truncations(pairs, left_map, right_map, evidence_map)
    save_intermediate(run_dir, "truncation_flags.json", {
        pair_id: asdict(flag) for pair_id, flag in truncation_flags.items()
    })

    # ── 步骤 6.6：OCR 截断局部扩展修复 ────────────────────────────
    truncation_repairs = {}
    if truncation_flags and not args.dry_run:
        from pmod.llm.qwen_client import QwenClient
        from pmod.processing.truncation_repairer import (
            repair_results_to_dict,
            repair_truncations,
        )
        from pmod.utils.cache import FileCache

        vl_cfg = models.get("qwen_vl", {})
        vl_api_key = os.environ.get(vl_cfg.get("api_key_env", "QWEN_API_KEY"), "") or None
        vl_client = QwenClient(
            endpoint=vl_cfg.get("endpoint", ""),
            model=vl_cfg.get("model", ""),
            api_key=vl_api_key,
            timeout=120,
        )
        repair_cache = FileCache(run_dir / "truncation_repair" / "cache")
        truncation_repairs = repair_truncations(
            pairs=pairs,
            left_map=left_map,
            right_map=right_map,
            truncation_flags=truncation_flags,
            left_pdf_path=args.left,
            right_pdf_path=args.right,
            run_dir=run_dir,
            client=vl_client,
            cache=repair_cache,
            dpi=int(proc.get("render_dpi", 200)),
            max_repairs=int(proc.get("truncation_repair_max_pairs", 0)),
        )
        save_intermediate(run_dir, "truncation_repairs.json", repair_results_to_dict(truncation_repairs))
    elif truncation_flags:
        logger.info("干跑模式，跳过 OCR 截断局部修复")
        save_intermediate(run_dir, "truncation_repairs.json", {})

    # ── 步骤 6.7：落单缺失/新增局部可见性核验 ─────────────────────
    # 对 missing/extra 不直接交给 LLM 判“缺失/新增”，先双向查对侧 PDF
    # 原图附近区域；若原图可见且与落单条款一致，则说明是 OCR/切块漏识别。
    orphan_presence_repairs = {}
    presence_pairs = [p for p in pairs if p.match_type in ("missing_in_right", "extra_in_right")]
    if presence_pairs and not args.dry_run:
        from pmod.llm.qwen_client import QwenClient
        from pmod.processing.orphan_presence_repairer import (
            repair_orphan_presence,
            repair_results_to_dict as orphan_repair_results_to_dict,
        )
        from pmod.utils.cache import FileCache

        vl_cfg = models.get("qwen_vl", {})
        vl_api_key = os.environ.get(vl_cfg.get("api_key_env", "QWEN_API_KEY"), "") or None
        vl_client = QwenClient(
            endpoint=vl_cfg.get("endpoint", ""),
            model=vl_cfg.get("model", ""),
            api_key=vl_api_key,
            timeout=120,
        )
        orphan_cache = FileCache(run_dir / "orphan_presence_repair" / "cache")
        orphan_presence_repairs = repair_orphan_presence(
            pairs=pairs,
            left_map=left_map,
            right_map=right_map,
            left_pdf_path=args.left,
            right_pdf_path=args.right,
            run_dir=run_dir,
            client=vl_client,
            cache=orphan_cache,
            dpi=int(proc.get("render_dpi", 200)),
            max_repairs=int(proc.get("orphan_presence_repair_max_pairs", 0)),
        )
        save_intermediate(
            run_dir,
            "orphan_presence_repairs.json",
            orphan_repair_results_to_dict(orphan_presence_repairs),
        )
    elif presence_pairs:
        logger.info("干跑模式，跳过落单缺失/新增局部可见性核验")
        save_intermediate(run_dir, "orphan_presence_repairs.json", {})

    # ── 步骤 7：LLM 语义判断 ──────────────────────────────────────
    logger.info("步骤 7/8: LLM 语义判断")
    from pmod.llm.semantic_judge import judge_pairs_with_llm
    from pmod.utils.cache import FileCache

    cache_dir = run_dir / "intermediate" / "llm_cache"
    cache = FileCache(cache_dir)
    max_pairs = int(proc.get("llm_max_pairs", 20))

    if args.dry_run:
        logger.info("干跑模式，跳过 LLM 调用")
        from pmod.models.schemas import LLMJudgeResult
        llm_results = [
            LLMJudgeResult(
                pair_id=p.pair_id,
                is_different=False,
                diff_type="未调用LLM（干跑）",
                severity="none",
                summary="干跑模式跳过",
                diff_confidence=0.5,
                need_human_review=p.need_human_review,
            )
            for p in pairs
        ]
    else:
        from pmod.llm.qwen_client import QwenClient
        qwen_cfg = models.get("qwen_text", {})
        api_key = os.environ.get(qwen_cfg.get("api_key_env", "QWEN_API_KEY"), "")
        client = QwenClient(
            endpoint=qwen_cfg.get("endpoint", ""),
            model=qwen_cfg.get("model", ""),
            api_key=api_key,
            timeout=120,
        )
        llm_results = judge_pairs_with_llm(
            pairs, left_map, right_map, evidence_map, client, cache, max_pairs,
            truncation_flags=truncation_flags,
            truncation_repairs=truncation_repairs,
            orphan_presence_repairs=orphan_presence_repairs,
        )

    save_intermediate(run_dir, "llm_results.json", llm_results)

    # ── 步骤 8：合并结果 + 导出 ───────────────────────────────────
    logger.info("步骤 8/8: 合并结果并导出")

    ext_thr = float(proc.get("extraction_confidence_threshold", 0.75))
    match_thr = float(proc.get("match_confidence_threshold", 0.75))
    diff_thr = float(proc.get("diff_confidence_threshold", 0.70))

    diff_results = _merge_results(
        pairs, left_map, right_map, llm_results,
        ext_thr, match_thr, diff_thr,
        parse_issues=_parse_issues,
        truncation_flags=truncation_flags,
        truncation_repairs=truncation_repairs,
        orphan_presence_repairs=orphan_presence_repairs,
        evidence_map=evidence_map,
    )
    diff_results.extend(_build_parse_issue_results(_parse_issues, start_index=len(diff_results)))

    from pmod.exporters.json_exporter import save_output
    from pmod.exporters.excel_exporter import export_diagnostics_excel, export_excel

    save_output(run_dir, "diff_results.json", diff_results)
    export_excel(run_dir, diff_results)
    export_diagnostics_excel(run_dir, diff_results)

    logger.info("=" * 60)
    logger.info("比对完成！")
    logger.info(f"  差异数量: {len(diff_results)}")
    logger.info(f"  JSON:  {run_dir}/output/diff_results.json")
    logger.info(f"  Excel: {run_dir}/output/diff_results.xlsx")
    logger.info(f"  诊断Excel: {run_dir}/output/diff_diagnostics.xlsx")
    logger.info("=" * 60)


def _merge_results(
    pairs, left_map, right_map, llm_results,
    ext_thr, match_thr, diff_thr,
    parse_issues=None,
    truncation_flags=None,
    truncation_repairs=None,
    orphan_presence_repairs=None,
    evidence_map=None,
):
    from pmod.models.schemas import DiffResult

    llm_map = {r.pair_id: r for r in llm_results}
    diff_results = []
    diff_counter = 0

    for pair in pairs:
        llm = llm_map.get(pair.pair_id)
        if not llm or not llm.is_different:
            continue
        if llm.diff_type in ("无差异", "未调用LLM", "未调用LLM（干跑）"):
            continue

        lc = left_map.get(pair.left_clause_id or "")
        rc = right_map.get(pair.right_clause_id or "")

        if _should_suppress_repaired_truncation(pair, truncation_repairs or {}):
            logger.info(f"OCR截断局部修复一致，跳过报告: {pair.pair_id}")
            continue
        if _should_suppress_orphan_presence(pair, orphan_presence_repairs or {}):
            logger.info(f"落单项局部可见性核验一致，跳过报告: {pair.pair_id}")
            continue

        diff_counter += 1
        diff_id = f"diff_{diff_counter:04d}"

        left_text = lc.text if lc else ""
        right_text = rc.text if rc else ""
        left_pages = list(range(lc.page_start, lc.page_end + 1)) if lc else []
        right_pages = list(range(rc.page_start, rc.page_end + 1)) if rc else []

        is_presence_type = pair.match_type in ("extra_in_right", "missing_in_right")

        # 三类置信度
        extraction_conf = min(
            lc.confidence if lc and lc.confidence else 0.5,
            rc.confidence if rc and rc.confidence else 0.5,
        ) if (lc or rc) else 0.5
        diff_conf = llm.diff_confidence

        # 新增/缺失类：match_confidence 无意义，改用 presence_confidence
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

        # 复核原因
        review_reasons = []
        if extraction_conf < ext_thr and not is_presence_type:
            review_reasons.append(f"提取置信度低({extraction_conf:.2f})")
        if match_conf is not None and match_conf < match_thr:
            review_reasons.append(f"匹配置信度低({match_conf:.2f})")
        if diff_conf < diff_thr:
            review_reasons.append(f"判断置信度低({diff_conf:.2f})")

        # 新增/缺失类用业务语言描述复核原因
        if is_presence_type and not review_reasons:
            if pair.match_type == "extra_in_right":
                review_reasons.append("右侧存在新增内容，建议确认是否属于业务允许新增")
            else:
                review_reasons.append("左侧内容在右侧未找到对应内容，建议人工复核")
        elif llm.need_human_review and not review_reasons:
            review_reasons.append("LLM 建议人工复核")

        need_review = bool(review_reasons) or llm.need_human_review

        final_diff_type = llm.diff_type
        final_severity = llm.severity
        final_summary = llm.summary
        key_field_conflict = _has_key_field_conflict(evidence_map.get(pair.pair_id, []) if evidence_map else [])
        result_layer = _classify_result_layer(
            pair=pair,
            lc=lc,
            rc=rc,
            diff_type=final_diff_type,
            summary=final_summary,
            match_conf=match_conf,
            diff_conf=diff_conf,
            need_review=need_review,
            key_field_conflict=key_field_conflict,
        )
        if not key_field_conflict and _looks_like_ocr_truncation_issue(
            pair=pair,
            lc=lc,
            rc=rc,
            diff_type=final_diff_type,
            left_text=left_text,
            right_text=right_text,
        ):
            final_diff_type = "OCR文本不完整，需人工复核"
            final_severity = "medium" if final_severity == "high" else final_severity
            final_summary = (
                "一侧文本疑似为扫描/OCR截断后的可见片段，不能据此判定真实新增、缺失或实质变化，"
                "建议人工核查原PDF可见文字。"
            )
            if "扫描件/OCR文本疑似不完整，不能直接判定真实内容差异" not in review_reasons:
                review_reasons.append("扫描件/OCR文本疑似不完整，不能直接判定真实内容差异")
            need_review = True
            if result_layer != "merged_item":
                result_layer = "review_item"

        attachment_parse_issue = _looks_like_attachment_parse_issue(
            pair, lc, rc, left_map, right_map, parse_issues or []
        )
        signature_info_issue = _looks_like_signature_info_issue(pair, lc, rc)
        truncation_issue = _looks_like_truncation_issue(
            pair, lc, rc, truncation_flags or {}, truncation_repairs or {}
        )
        repair_parse_issue = _looks_like_truncation_repair_issue(pair, truncation_repairs or {})
        orphan_presence_issue = _looks_like_orphan_presence_issue(pair, orphan_presence_repairs or {})
        if key_field_conflict:
            final_diff_type = _key_field_diff_type(evidence_map.get(pair.pair_id, []) if evidence_map else [], final_diff_type)
            final_severity = "high" if _has_high_sensitivity_field(evidence_map.get(pair.pair_id, []) if evidence_map else []) else "medium"
            final_summary = _key_field_summary(evidence_map.get(pair.pair_id, []) if evidence_map else [], final_summary)
            if "关键字段存在明确差异，不能按OCR/匹配问题降级" not in review_reasons:
                review_reasons.append("关键字段存在明确差异，不能按OCR/匹配问题降级")
            need_review = bool(review_reasons) or llm.need_human_review
            result_layer = "confirmed_diff"
        elif truncation_issue:
            final_diff_type = "系统解析异常/OCR截断"
            final_severity = "low"
            final_summary = truncation_issue
            if "OCR文本疑似页底/跨页截断，未纳入合同差异判断" not in review_reasons:
                review_reasons.append("OCR文本疑似页底/跨页截断，未纳入合同差异判断")
            need_review = True
            result_layer = "parsing_issue"
        elif repair_parse_issue:
            final_diff_type = "系统解析异常/局部区域不可读"
            final_severity = "low"
            final_summary = repair_parse_issue
            if "OCR截断局部扩展后仍不可读，未纳入合同差异判断" not in review_reasons:
                review_reasons.append("OCR截断局部扩展后仍不可读，未纳入合同差异判断")
            need_review = True
            result_layer = "parsing_issue"
        elif orphan_presence_issue:
            final_diff_type = "系统解析异常/局部可见性核验"
            final_severity = "low"
            final_summary = orphan_presence_issue
            if "落单缺失/新增已做对侧原图局部核验，未纳入确认差异" not in review_reasons:
                review_reasons.append("落单缺失/新增已做对侧原图局部核验，未纳入确认差异")
            need_review = True
            result_layer = "parsing_issue"
        elif pair.match_type == "attachment_parse_issue_pair":
            final_diff_type = "解析异常/附件OCR不完整"
            final_severity = "medium"
            final_summary = (
                "同一附件在两侧均出现，但一侧仅识别到标题、签署或盖章信息，"
                "另一侧为较完整正文/表格；疑似扫描件附件OCR解析不完整，"
                "无法确认附件正文是否完整一致，需人工核查原PDF。"
            )
            if "附件一侧仅识别到标题/盖章，不能按真实新增或缺失处理" not in review_reasons:
                review_reasons.append("附件一侧仅识别到标题/盖章，不能按真实新增或缺失处理")
            need_review = True
            result_layer = "parsing_issue"
        elif attachment_parse_issue:
            final_diff_type = "解析异常/附件OCR不完整"
            final_severity = "medium"
            final_summary = attachment_parse_issue
            if "附件页存在OCR失败或解析不完整，不能直接判定为真实缺失/新增" not in review_reasons:
                review_reasons.append("附件页存在OCR失败或解析不完整，不能直接判定为真实缺失/新增")
            need_review = True
            result_layer = "parsing_issue"
        elif signature_info_issue:
            final_diff_type = "签署/盖章信息需复核"
            final_severity = "low"
            final_summary = signature_info_issue
            if "签署/盖章信息不作为正文条款差异，需按原件复核" not in review_reasons:
                review_reasons.append("签署/盖章信息不作为正文条款差异，需按原件复核")
            need_review = True
            result_layer = "review_item"

        if result_layer == "parsing_issue":
            final_severity = "low" if final_severity == "high" else final_severity
            if final_diff_type == "解析异常/附件OCR不完整":
                final_severity = "medium"
            elif final_diff_type == "系统解析异常/OCR截断":
                final_severity = "low"
            elif pair.match_type == "extra_in_right":
                final_diff_type = "解析异常/疑似未匹配"
            elif pair.match_type == "missing_in_right":
                final_diff_type = "解析异常/疑似未匹配"
            if "解析异常或结构标题项，不作为确认合同差异" not in review_reasons:
                review_reasons.append("解析异常或结构标题项，不作为确认合同差异")
            need_review = True
        elif result_layer == "merged_item":
            final_severity = "low" if final_severity == "high" else final_severity
            if "系统已归并或重新配对，建议抽查确认匹配关系" not in review_reasons:
                review_reasons.append("系统已归并或重新配对，建议抽查确认匹配关系")
            need_review = False
        elif result_layer == "review_item":
            final_severity = "medium" if final_severity == "high" else final_severity
            if is_presence_type:
                if final_diff_type == "签署/盖章信息需复核":
                    final_severity = "low"
                elif pair.match_type == "extra_in_right":
                    final_diff_type = "未匹配新增项，需复核"
                else:
                    final_diff_type = "未匹配缺失项，需复核"
            if "未进入确认差异清单，需人工复核原文或匹配关系" not in review_reasons:
                review_reasons.append("未进入确认差异清单，需人工复核原文或匹配关系")
            need_review = True

        # ── 目录错配兜底 ──────────────────────────────────────────
        # 当满足以下条件时，降级为"疑似目录错配/签章遮挡导致OCR不完整"：
        # 1. 差异类型为实质变化/缺失/新增
        # 2. 一侧文本极短（疑似目录条目或签章遮挡）
        # 3. 同侧存在重复 clause_no（非弱编号）
        #
        # 保护条件：以下情况不触发兜底，保留 LLM 原始判断：
        # - 匹配置信度和提取置信度都很高（>=0.85）
        # - 左右页码相同或相差<=1
        # - 左右 clause_no 相同
        # - 两侧 block_role 都不是 appendix_toc/appendix_body 混配
        if final_diff_type in ("实质变化", "缺失", "新增"):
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

            lc_dup = _has_meaningful_duplicate_no(lc, left_map)
            rc_dup = _has_meaningful_duplicate_no(rc, right_map)
            left_short = len((left_text or "").strip()) < 60
            right_short = len((right_text or "").strip()) < 60

            # 保护条件：高置信 + 同页 + 同编号 → 不触发兜底
            def _is_protected_from_toc_fallback() -> bool:
                # 匹配和提取置信度都高
                if extraction_conf < 0.85 or (match_conf is not None and match_conf < 0.85):
                    return False
                # 页码相同或相差<=1
                l_page = lc.page_start if lc else 0
                r_page = rc.page_start if rc else 0
                if abs(l_page - r_page) > 1:
                    return False
                # clause_no 相同
                l_no = (lc.clause_no or "").strip() if lc else ""
                r_no = (rc.clause_no or "").strip() if rc else ""
                if l_no != r_no:
                    return False
                # block_role 不是 appendix_toc/appendix_body 混配
                l_role = getattr(lc, 'block_role', None) or ""
                r_role = getattr(rc, 'block_role', None) or ""
                if {l_role, r_role} == {"appendix_toc", "appendix_body"}:
                    return False
                return True

            if (lc_dup or rc_dup) and (left_short or right_short) and not _is_protected_from_toc_fallback():
                final_diff_type = "疑似目录错配/签章遮挡导致OCR不完整"
                final_severity = "medium" if final_severity == "high" else final_severity
                final_summary = (
                    "同名条款存在多个候选（可能含目录条目），"
                    "且一侧OCR文本不完整，疑似匹配到目录条目或签章遮挡，需人工核查原件"
                )
                if "同名条款存在多个候选" not in " ".join(review_reasons):
                    review_reasons.append("同名条款存在多个候选，可能匹配到目录条目")
                if "扫描件疑似受签章" not in " ".join(review_reasons):
                    review_reasons.append("扫描件疑似受签章/公章遮挡，OCR文本不完整，建议核查原件")
                need_review = True
                result_layer = "review_item"

        result_layer = _classify_result_layer(
            pair=pair,
            lc=lc,
            rc=rc,
            diff_type=final_diff_type,
            summary=final_summary,
            match_conf=match_conf,
            diff_conf=diff_conf,
            need_review=need_review,
            key_field_conflict=key_field_conflict,
        )
        if key_field_conflict:
            result_layer = "confirmed_diff"
            final_severity = "high" if _has_high_sensitivity_field(evidence_map.get(pair.pair_id, []) if evidence_map else []) else "medium"
        if (
            final_diff_type == "系统解析异常/OCR截断"
            or str(final_diff_type or "").startswith("系统解析异常/")
            or str(final_diff_type or "").startswith("解析异常/")
        ):
            result_layer = "parsing_issue"
            final_severity = "low"

        diff_results.append(DiffResult(
            diff_id=diff_id,
            pair_id=pair.pair_id,
            diff_type=final_diff_type,
            severity=final_severity,
            summary=final_summary,
            details=llm.details,
            left_text=left_text,
            right_text=right_text,
            left_pages=left_pages,
            right_pages=right_pages,
            extraction_confidence=round(extraction_conf, 4),
            match_confidence=round(match_conf, 4) if match_conf is not None else None,
            diff_confidence=round(diff_conf, 4),
            presence_confidence=round(presence_conf, 4) if presence_conf is not None else None,
            confidence_level=conf_level,
            need_human_review=need_review,
            review_reasons=review_reasons,
            result_layer=result_layer,
        ))

    return diff_results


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
    lowered = text.lower()
    if "[ocr失败" in lowered or "ocr失败" in lowered:
        return "ocr_failed"
    if "空结果" in text:
        return "ocr_failed_empty_result"
    if "识别失败" in text:
        return "ocr_failed"
    return None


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
        return "[OCR失败" in text or "OCR失败" in text or "空结果" in text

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


_KEY_FIELD_LABELS = {
    "amount": "金额",
    "date": "日期",
    "percentage": "百分比/税率",
    "contract_no": "合同编号",
    "party": "合同主体",
    "period": "期限",
    "rate": "费率/税率",
}
_HIGH_SENSITIVITY_FIELDS = {"amount", "date", "percentage", "contract_no", "party", "period", "rate"}


def _has_key_field_conflict(evidence_items) -> bool:
    return any(_is_key_field_conflict(item) for item in evidence_items or [])


def _has_high_sensitivity_field(evidence_items) -> bool:
    return any(_evidence_field(item) in _HIGH_SENSITIVITY_FIELDS for item in evidence_items or [])


def _is_key_field_conflict(item) -> bool:
    field = _evidence_field(item)
    if field not in _HIGH_SENSITIVITY_FIELDS:
        return False
    left_value = _evidence_value(item, "left_value")
    right_value = _evidence_value(item, "right_value")
    return bool(left_value and right_value and left_value != right_value)


def _evidence_field(item) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, "field", "") or ""
    if isinstance(item, dict):
        return item.get("field") or ""
    return ""


def _evidence_value(item, name: str) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, name, "") or ""
    if isinstance(item, dict):
        return item.get(name) or ""
    return ""


def _key_field_diff_type(evidence_items, fallback: str) -> str:
    fields = {_evidence_field(item) for item in evidence_items or [] if _is_key_field_conflict(item)}
    if fields:
        labels = [_KEY_FIELD_LABELS.get(field, field) for field in sorted(fields)]
        return "关键字段变化/" + "、".join(labels)
    return fallback or "关键字段变化"


def _key_field_summary(evidence_items, fallback: str) -> str:
    parts = []
    for item in evidence_items or []:
        if not _is_key_field_conflict(item):
            continue
        field = _evidence_field(item)
        label = _KEY_FIELD_LABELS.get(field, field)
        left_value = _evidence_value(item, "left_value")
        right_value = _evidence_value(item, "right_value")
        parts.append(f"{label}: 左侧={left_value}，右侧={right_value}")
    if not parts:
        return fallback
    return "关键字段存在明确差异，需作为合同差异重点复核：" + "；".join(parts)


def _should_suppress_repaired_truncation(pair, truncation_repairs: dict) -> bool:
    repair = truncation_repairs.get(pair.pair_id) if truncation_repairs else None
    if not repair:
        return False
    from pmod.processing.truncation_repairer import repair_is_consistent, repair_status

    return repair_status(repair) == "continued_text_found" and repair_is_consistent(repair)


def _should_suppress_orphan_presence(pair, orphan_presence_repairs: dict) -> bool:
    repair = orphan_presence_repairs.get(pair.pair_id) if orphan_presence_repairs else None
    if not repair:
        return False
    from pmod.processing.orphan_presence_repairer import repair_is_present_and_consistent

    return repair_is_present_and_consistent(repair)


def _looks_like_orphan_presence_issue(pair, orphan_presence_repairs: dict) -> str | None:
    repair = orphan_presence_repairs.get(pair.pair_id) if orphan_presence_repairs else None
    if not repair:
        return None
    from pmod.processing.orphan_presence_repairer import repair_issue_summary, repair_status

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
        return "[文字不可见]" in text or "OCR失败" in text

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


def _parse_pdf(
    pdf_path: str,
    page_info: dict,
    source_file: str,
    run_dir: Path,
    proc: dict,
    models: dict,
    dry_run: bool,
    ocr_cfg: dict | None = None,
) -> tuple:
    """
    混合型 PDF 解析。

    Returns:
        (text_blocks, ocr_clauses, ocr_diag)
        text_blocks:  文本型页面的 DocumentBlock 列表（后续走 block_builder）
        ocr_clauses:  扫描型页面结构化 OCR 直出的 ClauseBlock 列表（跳过 block_builder）
        ocr_diag:     OCR 诊断信息 dict
    """
    from pmod.parsers.pdf_text_parser import parse_pdf_text_pages
    from pmod.parsers.pdf_renderer import render_scanned_pages
    from pmod.utils.cache import FileCache

    ocr_cfg = ocr_cfg or {}
    use_structured = ocr_cfg.get("mode", "structured_with_fallback") == "structured_with_fallback"

    pages = page_info["pages"]
    text_pages = [p for p in pages if p["recommended_parser"] == "pymupdf_text"]
    ocr_page_nos = [p["page"] for p in pages if p["recommended_parser"] == "ocr"]

    text_blocks = []
    ocr_clauses = []
    ocr_diag: dict = {}

    # 文本型页面
    if text_pages:
        text_blocks = parse_pdf_text_pages(pdf_path, text_pages, source_file=source_file)
        logger.info(f"{source_file}: 文本提取 {len(text_pages)} 页 -> {len(text_blocks)} 个块")

    # 扫描型页面
    if ocr_page_nos:
        pages_dir = run_dir / "pages" / source_file
        ocr_dir = run_dir / "ocr" / source_file

        if dry_run:
            logger.info(f"{source_file}: 干跑模式，跳过 OCR ({len(ocr_page_nos)} 页)")
            from pmod.parsers.ocr_vlm import ocr_pages_dry_run
            dry_blocks = ocr_pages_dry_run(ocr_page_nos, source_file)
            # 干跑时退化为普通 blocks，不走结构化
            text_blocks.extend(dry_blocks)
            ocr_diag = {"total_pages": len(ocr_page_nos), "structured_success_pages": 0,
                        "fallback_pages": len(ocr_page_nos),
                        "fallback_reasons": {"dry_run": len(ocr_page_nos)},
                        "clauses_from_structured_ocr": 0, "clauses_from_fallback": 0}
        else:
            dpi = int(proc.get("render_dpi", 200))
            max_side = int(proc.get("max_image_side", 2500))
            use_cache = bool(proc.get("use_cache", True))
            image_map = render_scanned_pages(
                pdf_path, ocr_page_nos, pages_dir,
                dpi=dpi, max_side=max_side, use_cache=use_cache,
            )

            vl_cfg = models.get("qwen_vl", {})
            api_key = os.environ.get(vl_cfg.get("api_key_env", "QWEN_API_KEY"), "") or None
            from pmod.llm.qwen_client import QwenClient
            vl_client = QwenClient(
                endpoint=vl_cfg.get("endpoint", ""),
                model=vl_cfg.get("model", ""),
                api_key=api_key,
                timeout=180,
            )
            ocr_cache = FileCache(ocr_dir / "cache")
            max_workers = int(proc.get("ocr_concurrency", 4))

            if use_structured:
                from pmod.parsers.ocr_clause_qwen_vl import structured_ocr_pages
                ocr_clauses, ocr_diag = structured_ocr_pages(
                    image_map, vl_client, ocr_cache, ocr_dir,
                    source_file=source_file, max_workers=max_workers,
                    enable_structured=True,
                )
                logger.info(
                    f"{source_file}: 结构化OCR {len(ocr_page_nos)} 页 -> "
                    f"{len(ocr_clauses)} 个条款块 "
                    f"(结构化={ocr_diag.get('structured_success_pages',0)} "
                    f"fallback={ocr_diag.get('fallback_pages',0)})"
                )
            else:
                from pmod.parsers.ocr_vlm import ocr_pages
                ocr_blocks = ocr_pages(
                    image_map, vl_client, ocr_cache, ocr_dir,
                    source_file=source_file, max_workers=max_workers,
                )
                text_blocks.extend(ocr_blocks)
                ocr_diag = {"total_pages": len(ocr_page_nos), "structured_success_pages": 0,
                            "fallback_pages": len(ocr_page_nos),
                            "fallback_reasons": {"blocks_only": len(ocr_page_nos)},
                            "clauses_from_structured_ocr": 0,
                            "clauses_from_fallback": len(ocr_blocks)}
                logger.info(f"{source_file}: 普通OCR {len(ocr_page_nos)} 页 -> {len(ocr_blocks)} 个块")

    text_blocks.sort(key=lambda b: (b.page, b.block_id))
    return text_blocks, ocr_clauses, ocr_diag


if __name__ == "__main__":
    main()

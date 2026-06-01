from __future__ import annotations
"""PDF 对比系统主入口。

用法：
  python3 -m pmod.main \\
    --left a.pdf \\
    --right b.pdf \\
    --run-dir runs/test \\
    --config pmod/config.yaml
"""

import argparse
import logging
import os
from dataclasses import asdict
from pathlib import Path

from pmod.parsers.pdf_parser import parse_pdf as _parse_pdf
from pmod.processing.clauses.parse_issues import (
    _build_parse_issue_results,
    _ensure_unique_clause_ids,
    _merge_parse_issues,
    _split_parse_issue_clauses,
)
from pmod.processing.results.assembler import merge_results as _merge_results

logger = logging.getLogger("pdf_compare")


def load_config(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError as e:
        logger.warning(f"配置文件加载失败，使用默认配置: {e}")
        return {}


def get_output_path(run_dir: str | Path, filename: str) -> Path:
    p = Path(run_dir) / "output" / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _make_qwen_vl_client(models: dict):
    from pmod.llm.qwen_client import QwenClient

    vl_cfg = models.get("qwen_vl", {})
    vl_api_key = os.environ.get(vl_cfg.get("api_key_env", "QWEN_API_KEY"), "") or None
    return QwenClient(
        endpoint=vl_cfg.get("endpoint", ""),
        model=vl_cfg.get("model", ""),
        api_key=vl_api_key,
        timeout=120,
    )


def main():
    parser = argparse.ArgumentParser(description="PDF 合同对比系统 P0")
    parser.add_argument("--left", required=True, help="左侧 PDF（基准）")
    parser.add_argument("--right", required=True, help="右侧 PDF（待核）")
    parser.add_argument("--run-dir", required=True, help="运行目录")
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"), help="配置文件路径")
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
    from pmod.processing.clauses.normalizer import normalize_blocks

    left_blocks = normalize_blocks(left_blocks)
    right_blocks = normalize_blocks(right_blocks)

    save_intermediate(run_dir, "left_blocks.json", left_blocks)
    save_intermediate(run_dir, "right_blocks.json", right_blocks)

    # ── 步骤 4：条款块生成 ────────────────────────────────────────
    logger.info("步骤 4/8: 条款块生成")
    from pmod.processing.clauses.block_builder import build_clause_blocks

    left_clauses = build_clause_blocks(left_blocks)
    right_clauses = build_clause_blocks(right_blocks)

    # 合并结构化 OCR 直出的条款（扫描页已经是 ClauseBlock，文本页走 block_builder）
    left_clauses = left_clauses + _left_ocr_clauses
    right_clauses = right_clauses + _right_ocr_clauses
    # 按页码排序
    left_clauses.sort(key=lambda c: (c.page_start, c.clause_id))
    right_clauses.sort(key=lambda c: (c.page_start, c.clause_id))

    # ── 步骤 4.2：无编号续段吸收 ─────────────────────────────────
    from pmod.processing.clauses.continuation_absorber import absorb_continuations
    left_clauses, _left_absorbed = absorb_continuations(left_clauses)
    right_clauses, _right_absorbed = absorb_continuations(right_clauses)
    if _left_absorbed or _right_absorbed:
        logger.info(f"续段吸收: 左侧={len(_left_absorbed)} 右侧={len(_right_absorbed)}")

    # ── 步骤 4.3：条款内部编号二次切分 ───────────────────────────
    from pmod.processing.clauses.internal_resplit import resplit_internal_clause_numbers
    left_clauses, _left_internal_resplits = resplit_internal_clause_numbers(left_clauses)
    right_clauses, _right_internal_resplits = resplit_internal_clause_numbers(right_clauses)
    _internal_resplits = _left_internal_resplits + _right_internal_resplits
    if _internal_resplits:
        logger.info(
            f"条款内部编号二次切分: 左侧={len(_left_internal_resplits)} "
            f"右侧={len(_right_internal_resplits)}"
        )
        save_intermediate(run_dir, "clause_internal_resplits.json", _internal_resplits)

    # ── 步骤 4.4：附件跨页表格合并 ───────────────────────────────
    from pmod.processing.clauses.attachment_merger import merge_attachment_tables
    left_clauses, _left_attachment_merges = merge_attachment_tables(left_clauses)
    right_clauses, _right_attachment_merges = merge_attachment_tables(right_clauses)
    if _left_attachment_merges or _right_attachment_merges:
        logger.info(
            f"附件表格合并: 左侧={len(_left_attachment_merges)} "
            f"右侧={len(_right_attachment_merges)}"
        )

    # ── 步骤 4.5：解析失败块分离 ─────────────────────────────────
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

    # ── 步骤 4.6：条款重建诊断 ───────────────────────────────────
    ocr_cfg = config.get("ocr", {})
    if ocr_cfg.get("enable_sequence_diagnostics", True):
        from pmod.processing.clauses.sequence_diagnostics import (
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
    from pmod.processing.matcher.diagnostics import save_match_diagnostics

    _left_map_diag = {c.clause_id: c for c in left_clauses}
    _right_map_diag = {c.clause_id: c for c in right_clauses}
    save_match_diagnostics(run_dir, pairs, _left_map_diag, _right_map_diag,
                           resolution_examples=_resolution_examples)

    # ── 步骤 6：证据抽取 ──────────────────────────────────────────
    logger.info("步骤 6/8: 字段证据抽取")
    from pmod.processing.results.evidence import build_field_evidence

    left_map = {c.clause_id: c for c in left_clauses}
    right_map = {c.clause_id: c for c in right_clauses}
    evidence_map = build_field_evidence(pairs, left_map, right_map)

    evidence_serializable = {
        k: [asdict(e) for e in v] for k, v in evidence_map.items()
    }
    save_intermediate(run_dir, "evidence.json", evidence_serializable)

    # ── 步骤 6.4：解析异常再匹配（rematch Step 1） ───────────────
    # 在 truncation/orphan/evidence_subset 三条 repairer 之前先识别最明确的
    # 解析异常类（目前仅覆盖附件/表格 OCR 大段漏识），让下游直接拿 parsing_issue
    # 类标签，避免这些条目进入 confirmed_diff/merged_item 噪音区。
    from pmod.processing.repairs.parse_anomaly_rematch import (
        run_parse_anomaly_rematch,
        rematch_results_to_dict,
    )
    parse_anomaly_rematch_results = run_parse_anomaly_rematch(
        pairs=pairs,
        left_map=left_map,
        right_map=right_map,
        evidence_map=evidence_map,
        parse_issues=_parse_issues,
    )
    save_intermediate(
        run_dir,
        "parse_anomaly_rematch.json",
        rematch_results_to_dict(parse_anomaly_rematch_results),
    )
    if parse_anomaly_rematch_results:
        from collections import Counter
        cat_counts = Counter(
            r.category for r in parse_anomaly_rematch_results.values()
        )
        logger.info(
            f"解析异常再匹配: {len(parse_anomaly_rematch_results)} 对，分类={dict(cat_counts)}"
        )

    # ── 步骤 6.5：OCR 截断疑似检测 ────────────────────────────────
    from pmod.processing.repairs.truncation_detector import detect_truncations

    truncation_flags = detect_truncations(pairs, left_map, right_map, evidence_map)
    save_intermediate(run_dir, "truncation_flags.json", {
        pair_id: asdict(flag) for pair_id, flag in truncation_flags.items()
    })

    # ── 步骤 6.6：OCR 截断局部扩展修复 ────────────────────────────
    truncation_repairs = {}
    if truncation_flags and not args.dry_run:
        from pmod.processing.repairs.truncation_repairer import (
            repair_results_to_dict,
            repair_truncations,
        )
        from pmod.utils.cache import FileCache

        vl_client = _make_qwen_vl_client(models)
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
        from pmod.processing.repairs.orphan_presence_repairer import (
            repair_orphan_presence,
            repair_results_to_dict as orphan_repair_results_to_dict,
        )
        from pmod.utils.cache import FileCache

        vl_client = _make_qwen_vl_client(models)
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

    # ── 步骤 6.8：关键字段子集缺失局部核验 ─────────────────────────
    # 对“高敏字段一侧为另一侧真子集，且缺失侧来自 OCR”的 matched pair，
    # 先回到缺失侧原图读取局部区域，再决定是真差异还是 OCR 漏抽。
    evidence_subset_repairs = {}
    subset_candidates = [
        p for p in pairs
        if p.match_type not in ("missing_in_right", "extra_in_right", "attachment_parse_issue_pair")
        and evidence_map.get(p.pair_id)
    ]
    if subset_candidates and not args.dry_run:
        from pmod.processing.repairs.evidence_subset_repairer import (
            repair_evidence_subsets,
            repair_results_to_dict as evidence_subset_results_to_dict,
        )
        from pmod.utils.cache import FileCache

        vl_client = _make_qwen_vl_client(models)
        evidence_subset_cache = FileCache(run_dir / "evidence_subset_repair" / "cache")
        evidence_subset_repairs = repair_evidence_subsets(
            pairs=pairs,
            left_map=left_map,
            right_map=right_map,
            evidence_map=evidence_map,
            left_pdf_path=args.left,
            right_pdf_path=args.right,
            run_dir=run_dir,
            client=vl_client,
            cache=evidence_subset_cache,
            dpi=int(proc.get("render_dpi", 200)),
            max_repairs=int(proc.get("evidence_subset_repair_max_pairs", 0)),
        )
        save_intermediate(
            run_dir,
            "evidence_subset_repairs.json",
            evidence_subset_results_to_dict(evidence_subset_repairs),
        )
    elif subset_candidates:
        logger.info("干跑模式，跳过关键字段子集缺失局部核验")
        save_intermediate(run_dir, "evidence_subset_repairs.json", {})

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

    diff_results, suppressed_diffs = _merge_results(
        pairs, left_map, right_map, llm_results,
        ext_thr, match_thr, diff_thr,
        parse_issues=_parse_issues,
        truncation_flags=truncation_flags,
        truncation_repairs=truncation_repairs,
        orphan_presence_repairs=orphan_presence_repairs,
        evidence_subset_repairs=evidence_subset_repairs,
        parse_anomaly_rematch_results=parse_anomaly_rematch_results,
        evidence_map=evidence_map,
        include_suppressed=True,
    )
    diff_results.extend(_build_parse_issue_results(_parse_issues, start_index=len(diff_results)))

    from pmod.exporters.json_exporter import save_output
    from pmod.exporters.excel_exporter import export_diagnostics_excel, export_excel

    save_output(run_dir, "diff_results.json", diff_results)
    save_output(run_dir, "suppressed_diffs.json", suppressed_diffs)
    export_excel(run_dir, diff_results)
    export_diagnostics_excel(run_dir, diff_results, suppressed_diffs=suppressed_diffs)

    logger.info("=" * 60)
    logger.info("比对完成！")
    logger.info(f"  差异数量: {len(diff_results)}")
    logger.info(f"  JSON:  {run_dir}/output/diff_results.json")
    logger.info(f"  Excel: {run_dir}/output/diff_results.xlsx")
    logger.info(f"  诊断Excel: {run_dir}/output/diff_diagnostics.xlsx")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()

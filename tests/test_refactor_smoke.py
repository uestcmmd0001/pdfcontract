from __future__ import annotations

import json
import tempfile
import unittest

from pmod.models.schemas import ClauseBlock, LLMJudgeResult, MatchedPair
from pmod.processing.clauses.parse_issues import (
    _build_parse_issue_results,
    _parse_issue_reason,
    _split_parse_issue_clauses,
)
from pmod.processing.clauses.parse_issue_markers import (
    format_ocr_failure_text,
    is_ocr_failure_text,
    parse_failure_reason,
)
from pmod.processing.clauses.internal_resplit import resplit_internal_clause_numbers
from pmod.processing.matcher.diagnostics import save_match_diagnostics
from pmod.processing.matcher.repairs.registry import repair_rounds
from pmod.processing.repairs.evidence_subset_repairer import (
    _detect_candidates as _detect_evidence_subset_candidates,
    _field_consistency as _evidence_subset_field_consistency,
)
from pmod.processing.repairs.parse_anomaly_rematch import (
    REMATCH_STATUS_UNRESOLVED,
    run_parse_anomaly_rematch,
)
from pmod.parsers.ocr_clause_qwen_vl import _merge_tables_into_structured_clauses
from pmod.processing.results.assembler import merge_results


class RefactorSmokeTest(unittest.TestCase):
    def _clause(
        self,
        clause_id: str,
        source_file: str,
        text: str,
        *,
        clause_no: str | None = "1",
        page: int = 1,
        confidence: float = 0.95,
    ) -> ClauseBlock:
        return ClauseBlock(
            clause_id=clause_id,
            source_file=source_file,
            clause_no=clause_no,
            title=text[:20],
            text=text,
            source_blocks=[],
            page_start=page,
            page_end=page,
            bbox_list=[],
            confidence=confidence,
        )

    def _llm(
        self,
        pair_id: str,
        *,
        diff_type: str = "实质变化",
        severity: str = "high",
        summary: str = "存在差异",
        diff_confidence: float = 0.95,
    ) -> LLMJudgeResult:
        return LLMJudgeResult(
            pair_id=pair_id,
            is_different=True,
            diff_type=diff_type,
            severity=severity,
            summary=summary,
            diff_confidence=diff_confidence,
        )

    def test_parse_issue_helpers_still_build_diff_results(self):
        clause = ClauseBlock(
            clause_id="left_ocr_failed_001",
            source_file="left",
            clause_no=None,
            title=None,
            text="[OCR失败] 空结果",
            source_blocks=[],
            page_start=3,
            page_end=3,
            bbox_list=[],
        )

        normal, issues = _split_parse_issue_clauses([clause], "left")
        results = _build_parse_issue_results(issues)

        self.assertEqual(normal, [])
        self.assertEqual(len(issues), 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result_layer, "parsing_issue")
        self.assertEqual(results[0].left_pages, [3])

    def test_ocr_failure_marker_contract_includes_recognition_failure(self):
        clause = self._clause(
            "left_ocr_failed_002",
            "left",
            "识别失败：页面模糊",
            clause_no=None,
        )

        self.assertTrue(is_ocr_failure_text(clause.text))
        self.assertEqual(parse_failure_reason(clause.text), "ocr_failed")
        self.assertEqual(_parse_issue_reason(clause), "ocr_failed")
        self.assertEqual(format_ocr_failure_text("识别失败"), "[OCR失败: 识别失败]")

    def test_result_layer_treats_recognition_failure_as_parsing_issue(self):
        from pmod.processing.results.layers import _classify_result_layer

        left = self._clause(
            "left_ocr_failed_003",
            "left",
            "识别失败：页面模糊",
            clause_no=None,
        )
        pair = MatchedPair(
            pair_id="pair_ocr_failed",
            left_clause_id=left.clause_id,
            right_clause_id=None,
            match_type="missing_in_right",
            match_score=0.0,
            match_confidence=0.0,
        )

        self.assertEqual(
            _classify_result_layer(
                pair,
                left,
                None,
                diff_type="缺失",
                summary="识别失败",
                match_conf=0.0,
                diff_conf=0.0,
                need_review=True,
            ),
            "parsing_issue",
        )

    def test_result_assembler_basic_difference_path(self):
        left = self._clause("left_001", "left", "合同金额为100元")
        right = self._clause("right_001", "right", "合同金额为200元")
        pair = MatchedPair(
            pair_id="pair_001",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.95,
            match_confidence=0.95,
        )
        llm = self._llm(pair.pair_id, summary="金额发生变化")

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [llm],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].pair_id, "pair_001")
        self.assertEqual(results[0].result_layer, "confirmed_diff")

    def test_key_field_conflict_forces_confirmed_diff(self):
        left = self._clause("left_001", "left", "合同金额为100元")
        right = self._clause("right_001", "right", "合同金额为200元")
        pair = MatchedPair(
            pair_id="pair_key",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, diff_type="疑似OCR错误", severity="medium")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "amount", "left_value": "100", "right_value": "200"}
                ]
            },
        )

        self.assertEqual(results[0].result_layer, "confirmed_diff")
        self.assertTrue(results[0].diff_type.startswith("关键字段变化/"))

    def test_key_field_subset_repair_suppresses_verified_ocr_miss(self):
        left = self._clause("left_001", "left", "支付比例为97%、3%、0.1%")
        right = self._clause("right_scl_001", "right", "支付比例为97%、3%")
        right.source_blocks = ["right_scl_001"]
        pair = MatchedPair(
            pair_id="pair_subset",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, summary="百分比缺失")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "percentage", "left_value": "97%、3%、0.1%", "right_value": "97%、3%"}
                ]
            },
            evidence_subset_repairs={
                pair.pair_id: {
                    "status": "found",
                    "verified_consistent": True,
                    "target_side": "right",
                    "pages": [1],
                    "missing_values": ["0.1%"],
                }
            },
        )

        self.assertEqual(results, [])

    def test_suppressed_audit_is_emitted_for_verified_ocr_miss(self):
        left = self._clause("left_001", "left", "支付比例为97%、3%、0.1%")
        right = self._clause("right_scl_001", "right", "支付比例为97%、3%")
        right.source_blocks = ["right_scl_001"]
        pair = MatchedPair(
            pair_id="pair_subset_audit",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        results, suppressed = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, summary="百分比缺失")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "percentage", "left_value": "97%、3%、0.1%", "right_value": "97%、3%"}
                ]
            },
            evidence_subset_repairs={
                pair.pair_id: {
                    "status": "found",
                    "verified_consistent": True,
                    "target_side": "right",
                    "pages": [1],
                    "missing_values": ["0.1%"],
                }
            },
            include_suppressed=True,
        )

        self.assertEqual(results, [])
        self.assertEqual(len(suppressed), 1)
        self.assertEqual(suppressed[0].pair_id, pair.pair_id)
        self.assertEqual(suppressed[0].suppressed_by, "evidence_subset_verified")
        self.assertEqual(suppressed[0].left_pages, [1])
        self.assertEqual(suppressed[0].right_pages, [1])
        self.assertEqual(suppressed[0].evidence[0]["field"], "percentage")

    def test_key_field_subset_unreadable_beats_confirmed_diff(self):
        left = self._clause("left_001", "left", "支付比例为97%、3%、0.1%")
        right = self._clause("right_scl_001", "right", "支付比例为97%、3%")
        right.source_blocks = ["right_scl_001"]
        pair = MatchedPair(
            pair_id="pair_subset_unreadable",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, summary="百分比缺失")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "percentage", "left_value": "97%、3%、0.1%", "right_value": "97%、3%"}
                ]
            },
            evidence_subset_repairs={
                pair.pair_id: {
                    "status": "unreadable",
                    "verified_consistent": False,
                    "target_side": "right",
                    "pages": [1],
                    "missing_values": ["0.1%"],
                    "reason": "局部区域不可读",
                    "image_path": "crop.png",
                }
            },
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result_layer, "parsing_issue")
        self.assertEqual(results[0].diff_type, "系统解析异常/关键字段OCR漏抽核验")

    def test_number_only_identical_text_is_suppressed_with_audit(self):
        left = self._clause(
            "left_number",
            "left",
            "(11)园区物业公司为北京金诺威物业管理公司,管理要求经发包人审批后实施.",
            clause_no="(11)",
        )
        right = self._clause(
            "right_number",
            "right",
            "（2）园区物业公司为北京金诺威物业管理公司，管理要求经发包人审批后实施。",
            clause_no="（2）",
        )
        pair = MatchedPair(
            pair_id="pair_number_only",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="text",
            match_score=0.89,
            match_confidence=0.85,
        )
        llm = self._llm(
            pair.pair_id,
            diff_type="非实质差异",
            severity="low",
            summary="条款编号不同，但正文内容完全一致。",
        )
        llm.details = [{"field": "条款编号", "left_value": "(11)", "right_value": "（2）"}]

        results, suppressed = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [llm],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(results, [])
        self.assertEqual(len(suppressed), 1)
        self.assertEqual(suppressed[0].suppressed_by, "number_only_text_identical")

    def test_parent_group_covered_low_confidence_noise_is_suppressed_with_audit(self):
        left_parent = self._clause("left_44", "left", "44.合同生效与终止", clause_no="44")
        left_child_1 = self._clause("left_44_1", "left", "44.1 双方在协议书中约定合同生效方式.", clause_no="44.1")
        left_child_2 = self._clause(
            "left_44_2",
            "left",
            "44.2 合同双方履行合同全部义务,竣工结算价款支付完毕,本合同即告终止.",
            clause_no="44.2",
        )
        right_parent = self._clause(
            "right_44",
            "right",
            "44. 合同生效与终止\n"
            "双方在协议书中约定合同生效方式。\n"
            "合同双方履行合同全部义务，竣工结算价款支付完毕，本合同即告终止。\n"
            "合同的权利义务终止后，发包人与承包人应当遵循诚实信用原则。",
            clause_no="44",
        )
        pairs = [
            MatchedPair("pair_44", left_parent.clause_id, right_parent.clause_id, "covered_by_parent", 0.92, 0.85, True),
            MatchedPair("pair_44_1", left_child_1.clause_id, right_parent.clause_id, "covered_by_parent", 0.91, 0.85, True),
            MatchedPair("pair_44_2", left_child_2.clause_id, right_parent.clause_id, "low_confidence", 0.67, 0.65, True),
        ]
        llms = [
            LLMJudgeResult(pairs[0].pair_id, True, "已被父条款覆盖，需复核", "low", "父条款覆盖", diff_confidence=0.85),
            LLMJudgeResult(pairs[1].pair_id, True, "已被父条款覆盖，需复核", "low", "父条款覆盖", diff_confidence=0.85),
            self._llm(
                pairs[2].pair_id,
                diff_type="非实质差异",
                severity="low",
                summary="右侧父条款包含附随义务条款，左侧无此内容。",
            ),
        ]

        results, suppressed = merge_results(
            pairs,
            {
                left_parent.clause_id: left_parent,
                left_child_1.clause_id: left_child_1,
                left_child_2.clause_id: left_child_2,
            },
            {right_parent.clause_id: right_parent},
            llms,
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertNotIn("pair_44_2", {r.pair_id for r in results})
        self.assertIn("pair_44_2", {s.pair_id for s in suppressed})
        record = next(s for s in suppressed if s.pair_id == "pair_44_2")
        self.assertEqual(record.suppressed_by, "parent_group_covered")
        self.assertEqual(record.details["parent_clause_id"], right_parent.clause_id)

    def _covered_parent_case(self, *, parent_text: str | None = None):
        child_1 = self._clause("left_cp_44", "left", "44.合同生效与终止", clause_no="44")
        child_2 = self._clause("left_cp_44_1", "left", "44.1 双方在协议书中约定合同生效方式。", clause_no="44.1")
        child_3 = self._clause("left_cp_44_3", "left", "44.3 合同终止后双方遵循诚实信用原则。", clause_no="44.3")
        parent = self._clause(
            "right_cp_44",
            "right",
            parent_text or (
                "44.合同生效与终止\n"
                "44.1 双方在协议书中约定合同生效方式。\n"
                "44.3 合同终止后双方遵循诚实信用原则。"
            ),
            clause_no="44",
        )
        pairs = [
            MatchedPair("pair_cp_1", child_1.clause_id, parent.clause_id, "covered_by_parent", 0.92, 0.85, True),
            MatchedPair("pair_cp_2", child_2.clause_id, parent.clause_id, "covered_by_parent", 0.91, 0.85, True),
            MatchedPair("pair_cp_3", child_3.clause_id, parent.clause_id, "covered_by_parent", 0.91, 0.85, True),
        ]
        llms = [
            LLMJudgeResult(p.pair_id, True, "已被父条款覆盖，需复核", "low", "父条款覆盖", diff_confidence=0.85)
            for p in pairs
        ]
        left_map = {c.clause_id: c for c in (child_1, child_2, child_3)}
        right_map = {parent.clause_id: parent}
        return pairs, left_map, right_map, llms

    def test_covered_parent_aligned_group_is_suppressed_with_audit(self):
        pairs, left_map, right_map, llms = self._covered_parent_case()

        results, suppressed = merge_results(
            pairs,
            left_map,
            right_map,
            llms,
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(results, [])
        self.assertEqual(len(suppressed), 3)
        self.assertEqual({s.suppressed_by for s in suppressed}, {"covered_parent_text_aligned"})
        self.assertEqual(suppressed[0].details["group"]["method"], "exact")

    def test_covered_parent_aligned_group_respects_key_field_conflict(self):
        pairs, left_map, right_map, llms = self._covered_parent_case()

        results, suppressed = merge_results(
            pairs,
            left_map,
            right_map,
            llms,
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pairs[1].pair_id: [
                    {"field": "amount", "left_value": "100", "right_value": "200"}
                ]
            },
            include_suppressed=True,
        )

        self.assertEqual(suppressed, [])
        self.assertEqual(len(results), 3)
        self.assertTrue(any(r.result_layer == "confirmed_diff" for r in results))

    def test_covered_parent_aligned_group_respects_length_ratio(self):
        long_child_text = "44.合同生效与终止 " + ("左侧较长文本" * 80)
        child_1 = self._clause("left_long_1", "left", long_child_text, clause_no="44")
        child_2 = self._clause("left_long_2", "left", "44.1 " + ("继续较长文本" * 60), clause_no="44.1")
        child_3 = self._clause("left_long_3", "left", "44.3 " + ("更多较长文本" * 60), clause_no="44.3")
        parent = self._clause("right_short_parent", "right", "44.合同生效与终止 " + ("短文本" * 80), clause_no="44")
        pairs = [
            MatchedPair("pair_len_1", child_1.clause_id, parent.clause_id, "covered_by_parent", 0.90, 0.85, True),
            MatchedPair("pair_len_2", child_2.clause_id, parent.clause_id, "covered_by_parent", 0.90, 0.85, True),
            MatchedPair("pair_len_3", child_3.clause_id, parent.clause_id, "covered_by_parent", 0.90, 0.85, True),
        ]
        llms = [
            LLMJudgeResult(p.pair_id, True, "已被父条款覆盖，需复核", "low", "父条款覆盖", diff_confidence=0.85)
            for p in pairs
        ]

        results, suppressed = merge_results(
            pairs,
            {c.clause_id: c for c in (child_1, child_2, child_3)},
            {parent.clause_id: parent},
            llms,
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(suppressed, [])
        self.assertEqual(len(results), 3)

    def test_covered_parent_single_pair_is_not_suppressed_by_group_rule(self):
        pairs, left_map, right_map, llms = self._covered_parent_case()

        results, suppressed = merge_results(
            pairs[:1],
            {pairs[0].left_clause_id: left_map[pairs[0].left_clause_id]},
            right_map,
            llms[:1],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(suppressed, [])
        self.assertEqual(len(results), 1)

    def test_covered_parent_group_requires_high_similarity(self):
        pairs, left_map, right_map, llms = self._covered_parent_case(
            parent_text="44.完全不同的合同条款内容，讲述付款、税率、工期和验收，与左侧文本主题不一致。"
        )

        results, suppressed = merge_results(
            pairs,
            left_map,
            right_map,
            llms,
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(suppressed, [])
        self.assertEqual(len(results), 3)

    def test_orphan_table_fragment_covered_by_opposite_table_is_suppressed(self):
        left_table = self._clause(
            "left_table_539",
            "left",
            (
                "43.本安全生产管理协议书作为合同附件。\n"
                "序号 类别 检查项目 问题描述 罚款金额 备注\n"
                "66 基坑工程 临电系统 临电系统未采用三级配电两级漏电保护系统 1000\n"
                "67 配电箱开关箱 开关箱末级无漏电保护器 1000\n"
                "68 坑壁开挖 深基坑开挖设置安全边坡不符合施工方案要求 5000\n"
                "69 深基坑支护不符合施工方案 5000\n"
                "70 深基坑土方超挖且支护不及时 2000\n"
                "71 过程管控 基坑周围堆放影响基坑安全的荷载 1000\n"
                "72 未按规定进行基坑支护变形监测 1000\n"
                "73 未按规定对毗邻建筑物和重要管线道路进行沉降观测 1000\n"
                "74 未采取专项防护措施 1000\n"
                "75 支护设施已产生局部变形且未采取有效措施 1000\n"
                "76 模板工程 过程管控 模板搭设未按照方案施工 5000\n"
                "77 基础承载力不满足施工方案要求 1000\n"
                "78 未按规范要求设置水平剪刀撑 1000\n"
                "79 支架高宽比超过规范要求 1000\n"
                "80 浇筑混凝土未按方案施工 1000\n"
                "81 模板支撑体系未提供产品合格证及质量检验报告 1000\n"
                "82 模板支撑体系未进行验收就投入使用 1000\n"
                "83 支架拆除前未确认混凝土强度达到设计要求 1000\n"
                "84 高处作业 过程管控 未使用双钩安全带 1000\n"
                "85 高处作业时作业人员未正确穿戴安全带 1000\n"
            ),
            clause_no="43",
            page=41,
        )
        left_table.block_role = "table"
        left_table.page_end = 47
        right_fragment = self._clause(
            "right_table_fragment",
            "right",
            (
                "序号 | 类别 | 检查项目 | 问题描述 | 罚款金额（元） | 备注\n"
                "66 | 基坑工程 | 临电系统 | 临电系统未采用三级配电两级漏电保护系统 | 1000\n"
                "67 | 配电箱开关箱 | 开关箱末级无漏电保护器 | 1000\n"
                "68 | 坑壁开挖 | 深基坑开挖设置安全边坡不符合施工方案要求 | 5000\n"
                "69 | 深基坑支护不符合施工方案 | 5000\n"
                "70 | 深基坑土方超挖且支护不及时 | 2000\n"
                "71 | 过程管控 | 基坑周围堆放影响基坑安全的荷载 | 1000\n"
                "72 | 未按规定进行基坑支护变形监测 | 1000\n"
                "73 | 未按规定对毗邻建筑物和重要管线道路进行沉降观测 | 1000\n"
                "76 | 模板工程 | 过程管控 | 模板搭设未按照方案施工 | 5000\n"
                "84 | 高处作业 | 过程管控 | 未使用双钩安全带 | 1000\n"
            ),
            clause_no=None,
            page=44,
        )
        right_fragment.block_role = "table"
        pair = MatchedPair(
            "pair_table_fragment",
            None,
            right_fragment.clause_id,
            "extra_in_right",
            0.0,
            0.0,
            True,
        )

        results, suppressed = merge_results(
            [pair],
            {left_table.clause_id: left_table},
            {right_fragment.clause_id: right_fragment},
            [self._llm(pair.pair_id, diff_type="新增", summary="右侧新增表格碎片")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(results, [])
        self.assertEqual(len(suppressed), 1)
        self.assertEqual(suppressed[0].suppressed_by, "table_fragment_covered_by_opposite_table")
        self.assertEqual(suppressed[0].details["coverage"]["opposite_clause_id"], left_table.clause_id)

    def test_orphan_table_fragment_not_suppressed_without_anchor_coverage(self):
        left_table = self._clause(
            "left_other_table",
            "left",
            "43.安全考核表\n序号 类别 检查项目 问题描述 罚款金额\n1 安全管理 未配备安全员 10000\n2 未建立责任制 1000\n" * 8,
            clause_no="43",
            page=41,
        )
        left_table.block_role = "table"
        right_fragment = self._clause(
            "right_quantity_fragment",
            "right",
            (
                "序号 | 子系统 | 项目名称 | 规格型号 | 单位 | 数量 | 综合单价 | 合价\n"
                "117 | 安防监控 | 交换机 | 海康威视 | 10口 | 千兆 | POE供电 | 个 | 1 | 650 | 650\n"
                "118 | 安防监控 | 交换机 | 海康威视 | 18口 | 千兆 | POE供电 | 个 | 1 | 1350 | 1350\n"
                "119 | 安防监控 | 交换机 | 海康威视 | 26口 | 千兆 | POE供电 | 个 | 1 | 1680 | 1680\n"
                "120 | 安防监控 | 光纤收发器 | 海康威视 | 单模 | 千兆 | 对 | 1 | 350 | 350\n"
            ),
            clause_no=None,
            page=74,
        )
        right_fragment.block_role = "table"
        pair = MatchedPair(
            "pair_quantity_fragment",
            None,
            right_fragment.clause_id,
            "extra_in_right",
            0.0,
            0.0,
            True,
        )

        results, suppressed = merge_results(
            [pair],
            {left_table.clause_id: left_table},
            {right_fragment.clause_id: right_fragment},
            [self._llm(pair.pair_id, diff_type="新增", summary="右侧新增工程量清单")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            include_suppressed=True,
        )

        self.assertEqual(suppressed, [])
        self.assertEqual(len(results), 1)

    def test_evidence_subset_detector_is_side_agnostic_and_ignores_large_attachment_party_gap(self):
        left = self._clause("left_001", "left", "支付比例为97%、3%")
        right = self._clause("right_scl_001", "right", "支付比例为97%、3%、0.1%")
        left.source_blocks = ["left_scl_001"]
        pair = MatchedPair(
            pair_id="pair_left_subset",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        candidates = _detect_evidence_subset_candidates(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            {
                pair.pair_id: [
                    {"field": "percentage", "left_value": "97%、3%", "right_value": "97%、3%、0.1%"}
                ]
            },
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].target_side, "left")
        self.assertEqual(candidates[0].missing_values, ["0.1%"])

        attachment_left = self._clause(
            "left_attachment",
            "left",
            "附件1 违规行为处罚标准表格 " + "表格正文" * 200,
            clause_no="附件1",
        )
        attachment_left.block_role = "table"
        attachment_right = self._clause(
            "right_scl_attachment",
            "right",
            "附件1-1：违规行为处罚标准 发包人：中冶京诚工程技术有限公司",
            clause_no="附件1",
        )
        attachment_right.source_blocks = ["right_scl_attachment"]
        attachment_right.block_role = "signature"
        attachment_pair = MatchedPair(
            pair_id="pair_attachment_party",
            left_clause_id=attachment_left.clause_id,
            right_clause_id=attachment_right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        attachment_candidates = _detect_evidence_subset_candidates(
            [attachment_pair],
            {attachment_left.clause_id: attachment_left},
            {attachment_right.clause_id: attachment_right},
            {
                attachment_pair.pair_id: [
                    {
                        "field": "party",
                        "left_value": "中冶京诚工程技术有限公司、北京中山消防保安技术有限公司",
                        "right_value": "中冶京诚工程技术有限公司",
                    }
                ]
            },
        )

        self.assertEqual(attachment_candidates, [])

    def test_evidence_subset_detector_ignores_large_attachment_amount_gap(self):
        attachment_left = self._clause(
            "left_attachment_amounts",
            "left",
            "附件1 违规行为处罚标准表格 金额50元 200元 1000元 10000元 " + "表格正文" * 200,
            clause_no="附件1",
        )
        attachment_left.block_role = "table"
        attachment_right = self._clause(
            "right_scl_attachment_amounts",
            "right",
            "附件1-1：违规行为处罚标准",
            clause_no="附件1",
        )
        attachment_right.source_blocks = ["right_scl_attachment_amounts"]
        attachment_right.block_role = "appendix_toc"
        attachment_pair = MatchedPair(
            pair_id="pair_attachment_amount",
            left_clause_id=attachment_left.clause_id,
            right_clause_id=attachment_right.clause_id,
            match_type="clause_no",
            match_score=0.90,
            match_confidence=0.90,
        )

        candidates = _detect_evidence_subset_candidates(
            [attachment_pair],
            {attachment_left.clause_id: attachment_left},
            {attachment_right.clause_id: attachment_right},
            {
                attachment_pair.pair_id: [
                    {
                        "field": "amount",
                        "left_value": "50元、200元、1000元、10000元",
                        "right_value": "50元",
                    }
                ]
            },
        )

        self.assertEqual(candidates, [])

    def test_evidence_subset_field_consistency_requires_visible_missing_values(self):
        consistency, ok = _evidence_subset_field_consistency(
            ["0.1%"],
            "本项目维修房间、区域分布零散，水电费用按0.1%计取。",
            "found",
        )

        self.assertTrue(ok)
        self.assertEqual(consistency, "missing_values_visible_in_pdf")

    def test_presence_pair_defaults_to_review_item(self):
        right = self._clause("right_extra", "right", "新增条款", clause_no=None)
        pair = MatchedPair(
            pair_id="pair_extra",
            left_clause_id=None,
            right_clause_id=right.clause_id,
            match_type="extra_in_right",
            match_score=0,
            match_confidence=0,
            need_human_review=True,
        )

        results = merge_results(
            [pair],
            {},
            {right.clause_id: right},
            [self._llm(pair.pair_id, diff_type="新增", severity="medium")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
        )

        self.assertEqual(results[0].result_layer, "review_item")
        self.assertEqual(results[0].diff_type, "未匹配新增项，需复核")
        self.assertIsNone(results[0].match_confidence)

    def test_consistent_truncation_repair_is_suppressed(self):
        left = self._clause("left_001", "left", "短文本")
        right = self._clause("right_001", "right", "短文本后续")
        pair = MatchedPair(
            pair_id="pair_repaired",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.80,
            match_confidence=0.80,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id)],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            truncation_repairs={
                pair.pair_id: {
                    "status": "continued_text_found",
                    "consistent_with_long_text": True,
                }
            },
        )

        self.assertEqual(results, [])

    def test_internal_resplit_splits_sequential_parenthesized_clauses(self):
        clause = self._clause(
            "right_clause_008",
            "right",
            "（11）承包人应接受园区物业公司的管理要求。\n"
            "（12）手续办理工作：承包人负责办理进入当地施工手续。",
            clause_no="（11）",
        )

        clauses, examples = resplit_internal_clause_numbers([clause])

        self.assertEqual([c.clause_no for c in clauses], ["（11）", "（12）"])
        self.assertEqual(len(examples), 1)
        self.assertEqual(clauses[0].clause_id, "right_clause_008")
        self.assertEqual(clauses[1].clause_id, "right_clause_008__resplit_02")

    def test_internal_resplit_does_not_split_inline_references(self):
        clause = self._clause(
            "left_clause_001",
            "left",
            "（11）承包人应接受管理要求，并参见第（12）条约定。",
            clause_no="（11）",
        )

        clauses, examples = resplit_internal_clause_numbers([clause])

        self.assertEqual(clauses, [clause])
        self.assertEqual(examples, [])

    def test_matcher_repair_round_order_is_explicit(self):
        self.assertEqual(
            [round_item.name for round_item in repair_rounds()],
            [
                "duplicate_candidates",
                "parent_children",
                "weak_local",
                "appendix_local",
                "covered_by_parent",
                "local_same_no",
                "contained_by_matched",
                "child_parent_cover",
                "structure_titles",
                "unmatched_mirrors",
                "duplicate_unmatched",
                "matched_duplicate",
                "attachment_issue",
            ],
        )

    def test_match_diagnostics_filters_round_stats_from_resolution_examples(self):
        left = self._clause("left_001", "left", "合同金额为100元")
        right = self._clause("right_001", "right", "合同金额为100元")
        pair = MatchedPair(
            pair_id="pair_001",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="text",
            match_score=0.92,
            match_confidence=0.95,
        )
        diagnostics = [
            {"__context_stats__": {"candidate_checked": 1}},
            {"__weak_local_stats__": {"matched_count": 2}},
            {"__local_same_no_stats__": {"repaired_count": 3}},
            {"left_clause_id": left.clause_id, "reason": "real_resolution"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_match_diagnostics(
                tmpdir,
                [pair],
                {left.clause_id: left},
                {right.clause_id: right},
                diagnostics,
            )
            data = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(
            data["duplicate_clause_resolution_examples"],
            [{"left_clause_id": left.clause_id, "reason": "real_resolution"}],
        )
        self.assertEqual(data["weak_context_diagnostics"]["candidate_weak_context_checked_count"], 1)

    def _attachment_clause(
        self,
        clause_id: str,
        source_file: str,
        text: str,
        *,
        clause_no: str = "附件1",
        page: int = 34,
        block_role: str = "appendix_body",
        is_ocr: bool = False,
    ) -> ClauseBlock:
        source_blocks = [f"{source_file}_ocr_p{page:03d}_001"] if is_ocr else [
            f"{source_file}_p{page:03d}_b0001"
        ]
        return ClauseBlock(
            clause_id=clause_id,
            source_file=source_file,
            clause_no=clause_no,
            title=text[:20],
            text=text,
            source_blocks=source_blocks,
            page_start=page,
            page_end=page,
            bbox_list=[],
            confidence=0.9,
            block_role=block_role,
        )

    def test_parse_anomaly_rematch_detects_attachment_title_only(self):
        long_text = "附件1-1:违规行为处罚标准\n" + "1 承包人维修人员出入园区须佩戴..." * 10
        long_clause = self._attachment_clause("left_001", "left", long_text)
        short_clause = self._attachment_clause(
            "right_scl_001", "right",
            "附件1-1：违规行为处罚标准\n发包人：xxx（盖章）\n承包人：yyy（盖章）",
            is_ocr=True,
        )
        pair = MatchedPair(
            pair_id="pair_attach",
            left_clause_id=long_clause.clause_id,
            right_clause_id=short_clause.clause_id,
            match_type="covered_by_parent",
            match_score=0.85,
            match_confidence=0.85,
        )

        results = run_parse_anomaly_rematch(
            [pair],
            {long_clause.clause_id: long_clause},
            {short_clause.clause_id: short_clause},
        )

        self.assertIn("pair_attach", results)
        self.assertEqual(results["pair_attach"].rematch_status, REMATCH_STATUS_UNRESOLVED)
        self.assertEqual(results["pair_attach"].category, "attachment_title_only")
        self.assertEqual(results["pair_attach"].short_side, "right")

    def test_parse_anomaly_rematch_skips_when_short_side_is_not_ocr(self):
        long_text = "附件1-1:违规行为处罚标准\n" + "正文内容" * 100
        long_clause = self._attachment_clause("left_001", "left", long_text)
        short_clause = self._attachment_clause(
            "right_001", "right",
            "附件1-1:违规行为处罚标准 发包人盖章 承包人盖章",
            is_ocr=False,  # not OCR
        )
        pair = MatchedPair(
            pair_id="pair_text_short",
            left_clause_id=long_clause.clause_id,
            right_clause_id=short_clause.clause_id,
            match_type="covered_by_parent",
            match_score=0.85,
            match_confidence=0.85,
        )

        results = run_parse_anomaly_rematch(
            [pair],
            {long_clause.clause_id: long_clause},
            {short_clause.clause_id: short_clause},
        )

        self.assertNotIn("pair_text_short", results)

    def test_parse_anomaly_rematch_protects_key_field_conflict(self):
        long_text = "附件 包含金额 100 元和日期 2025-01-01 等约定" * 30
        long_clause = self._attachment_clause("left_001", "left", long_text)
        short_clause = self._attachment_clause(
            "right_scl_001", "right",
            "附件1-1：处罚标准 发包人盖章 承包人盖章",
            is_ocr=True,
        )
        pair = MatchedPair(
            pair_id="pair_keyfield",
            left_clause_id=long_clause.clause_id,
            right_clause_id=short_clause.clause_id,
            match_type="covered_by_parent",
            match_score=0.85,
            match_confidence=0.85,
        )
        evidence_map = {
            "pair_keyfield": [
                {"field": "amount", "left_value": "100元", "right_value": "200元"}
            ]
        }

        results = run_parse_anomaly_rematch(
            [pair],
            {long_clause.clause_id: long_clause},
            {short_clause.clause_id: short_clause},
            evidence_map=evidence_map,
        )

        # key_field_conflict 保护：不进 rematch
        self.assertNotIn("pair_keyfield", results)

    def test_parse_anomaly_rematch_unresolved_yields_parsing_issue_diff(self):
        long_text = "附件1-1:违规处罚标准\n" + "明细行" * 100
        long_clause = self._attachment_clause("left_001", "left", long_text)
        short_clause = self._attachment_clause(
            "right_scl_001", "right",
            "附件1-1：违规处罚标准 发包人：xxx（盖章）",
            is_ocr=True,
        )
        pair = MatchedPair(
            pair_id="pair_unresolved",
            left_clause_id=long_clause.clause_id,
            right_clause_id=short_clause.clause_id,
            match_type="covered_by_parent",
            match_score=0.85,
            match_confidence=0.85,
        )

        rematch_results = run_parse_anomaly_rematch(
            [pair],
            {long_clause.clause_id: long_clause},
            {short_clause.clause_id: short_clause},
        )
        self.assertIn("pair_unresolved", rematch_results)

        diff_results, suppressed = merge_results(
            [pair],
            {long_clause.clause_id: long_clause},
            {short_clause.clause_id: short_clause},
            [self._llm(pair.pair_id, diff_type="新增")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            parse_anomaly_rematch_results=rematch_results,
            include_suppressed=True,
        )

        # unresolved 进主报告但 layer = parsing_issue
        self.assertEqual(len(diff_results), 1)
        self.assertEqual(diff_results[0].result_layer, "parsing_issue")
        self.assertEqual(diff_results[0].diff_type, "解析异常/附件OCR大段漏识")
        self.assertEqual(diff_results[0].severity, "low")
        self.assertTrue(diff_results[0].need_human_review)
        # 不应进 suppressed（unresolved 不是 verified_same）
        self.assertEqual(suppressed, [])

    def test_structured_ocr_table_rows_merge_into_attachment_clause(self):
        clauses = [
            {
                "clause_no": "附件1-1",
                "title": "违规行为处罚标准",
                "text": "附件1-1：违规行为处罚标准",
                "type": "appendix",
                "confidence": 0.9,
            }
        ]
        tables = [
            {
                "table_id": "table_1",
                "rows": [
                    ["序号", "违规行为", "违约金金额人民币"],
                    ["1", "承包人维修人员未佩戴出入证", "50/人/次"],
                    ["8", "维修区域随地大小便", "2000-5000/人/次"],
                ],
            }
        ]

        merged = _merge_tables_into_structured_clauses(clauses, tables)

        self.assertEqual(len(merged), 1)
        self.assertIn("附件1-1：违规行为处罚标准", merged[0]["text"])
        self.assertIn("[OCR表格: table_1]", merged[0]["text"])
        self.assertIn("承包人维修人员未佩戴出入证", merged[0]["text"])
        self.assertIn("2000-5000/人/次", merged[0]["text"])

    def test_key_field_missing_marker_is_downgraded_only_for_ocr_short_context(self):
        left = self._attachment_clause(
            "left_001",
            "left",
            "附件1-1：违规行为处罚标准\n发包人：甲公司\n承包人：乙公司\n" + "处罚明细" * 60,
            block_role="appendix_body",
        )
        right = self._attachment_clause(
            "right_scl_001",
            "right",
            "附件1-1：违规行为处罚标准",
            block_role="appendix_body",
            is_ocr=True,
        )
        pair = MatchedPair(
            pair_id="pair_missing_marker",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="low_confidence",
            match_score=0.72,
            match_confidence=0.75,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, diff_type="实质变化", severity="high")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "party", "left_value": "发包人：甲公司", "right_value": "（未找到）"}
                ]
            },
        )

        self.assertNotEqual(results[0].result_layer, "confirmed_diff")
        self.assertFalse(results[0].diff_type.startswith("关键字段变化/"))

    def test_key_field_missing_marker_still_conflicts_for_non_ocr_form_fill(self):
        left = self._clause("left_001", "left", "合同编号：\n签约日期：2025年12月")
        right = self._clause("right_001", "right", "合同编号：012025107\n签约日期：2025年12月29日")
        pair = MatchedPair(
            pair_id="pair_form_fill",
            left_clause_id=left.clause_id,
            right_clause_id=right.clause_id,
            match_type="clause_no",
            match_score=0.95,
            match_confidence=0.95,
        )

        results = merge_results(
            [pair],
            {left.clause_id: left},
            {right.clause_id: right},
            [self._llm(pair.pair_id, diff_type="实质变化", severity="high")],
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            evidence_map={
                pair.pair_id: [
                    {"field": "contract_no", "left_value": "（未找到）", "right_value": "012025107"}
                ]
            },
        )

        self.assertEqual(results[0].result_layer, "confirmed_diff")
        self.assertTrue(results[0].diff_type.startswith("关键字段变化/"))


if __name__ == "__main__":
    unittest.main()

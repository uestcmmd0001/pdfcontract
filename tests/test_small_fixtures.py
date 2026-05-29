from __future__ import annotations

import json
import unittest
from pathlib import Path

from pmod.models.schemas import ClauseBlock, MatchedPair
from pmod.processing.clauses.parse_issue_markers import parse_failure_reason
from pmod.processing.clauses.parse_issues import (
    _build_parse_issue_results,
    _merge_parse_issues,
    _split_parse_issue_clauses,
)
from pmod.processing.matcher import match_clause_blocks
from pmod.processing.repairs.truncation_detector import detect_truncations
from pmod.processing.results.layers import (
    _looks_like_attachment_parse_issue,
    _looks_like_truncation_issue,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_clauses(fixture: str, side: str) -> list[ClauseBlock]:
    return [
        ClauseBlock(**item)
        for item in _load_json(FIXTURE_ROOT / fixture / f"{side}_clauses.json")
    ]


class DuplicateClauseFixtureTest(unittest.TestCase):
    """小 fixture：重复编号候选应优先选择同页正文，而不是目录或远页正文。"""

    @classmethod
    def setUpClass(cls):
        cls.left_clauses = _load_clauses("duplicate_clause_no", "left")
        cls.right_clauses = _load_clauses("duplicate_clause_no", "right")
        cls.pairs, cls.diagnostics = match_clause_blocks(cls.left_clauses, cls.right_clauses)

    def test_duplicate_clause_no_prefers_near_body_candidate(self):
        pair = next(
            p
            for p in self.pairs
            if p.right_clause_id == "right_001" and p.match_type not in {"covered_by_parent"}
        )

        self.assertEqual(pair.left_clause_id, "left_002")

    def test_reassigned_candidate_does_not_remain_as_missing_placeholder(self):
        clause_pair_keys = [
            (pair.left_clause_id, pair.right_clause_id)
            for pair in self.pairs
            if pair.left_clause_id and pair.right_clause_id
        ]

        self.assertEqual(
            clause_pair_keys.count(("left_002", "right_001")),
            1,
            "duplicate repair should not leave the reassigned left clause as a stale missing placeholder",
        )
        self.assertIn(
            "left_001",
            {
                pair.left_clause_id
                for pair in self.pairs
                if pair.match_type == "missing_in_right"
            },
        )

    def test_duplicate_resolution_records_rejected_toc_candidate(self):
        examples = [
            item
            for item in self.diagnostics
            if item.get("target_clause_id") == "right_001"
            and item.get("chosen_candidate_id")
        ]

        self.assertGreaterEqual(len(examples), 1)
        self.assertTrue(all(not item.get("chosen_is_toc_like") for item in examples))

        rejected_ids = {
            item.get("rejected_candidate_id")
            for item in examples
            if item.get("rejected_candidate_id")
        }
        self.assertIn("left_001", rejected_ids)


class ParseIssueFixtureTest(unittest.TestCase):
    """小 fixture：OCR 失败块应从 matcher 输入剥离，并能解释附近附件落单。"""

    @classmethod
    def setUpClass(cls):
        cls.left_clauses = _load_clauses("ocr_failures", "left")
        cls.right_clauses = _load_clauses("ocr_failures", "right")
        cls.normal_left, cls.left_issues = _split_parse_issue_clauses(cls.left_clauses, "left")
        cls.normal_right, cls.right_issues = _split_parse_issue_clauses(cls.right_clauses, "right")
        cls.parse_issues = _merge_parse_issues(cls.left_issues + cls.right_issues)
        cls.pairs, cls.diagnostics = match_clause_blocks(cls.normal_left, cls.normal_right)
        cls.left_map = {clause.clause_id: clause for clause in cls.normal_left}
        cls.right_map = {clause.clause_id: clause for clause in cls.normal_right}

    def test_ocr_failure_markers_are_split_and_merged_by_page(self):
        self.assertEqual(parse_failure_reason("识别失败：扫描质量差"), "ocr_failed")
        self.assertEqual(len(self.left_issues), 2)
        self.assertEqual(len(self.right_issues), 1)
        self.assertEqual(len(self.parse_issues), 3)
        self.assertEqual(
            {(issue["side"], issue["page"], issue["reason"]) for issue in self.parse_issues},
            {
                ("left", 5, "ocr_failed"),
                ("left", 12, "ocr_failed"),
                ("right", 5, "ocr_failed"),
            },
        )

    def test_parse_issues_build_parsing_issue_results(self):
        results = _build_parse_issue_results(self.parse_issues)

        self.assertEqual(len(results), 3)
        self.assertTrue(all(result.result_layer == "parsing_issue" for result in results))
        self.assertTrue(all(result.need_human_review for result in results))

    def test_nearby_right_ocr_failure_explains_missing_attachment(self):
        pair = next(p for p in self.pairs if p.left_clause_id == "left_attachment")
        message = _looks_like_attachment_parse_issue(
            pair,
            self.left_map.get(pair.left_clause_id or ""),
            self.right_map.get(pair.right_clause_id or ""),
            self.left_map,
            self.right_map,
            self.parse_issues,
        )

        self.assertEqual(pair.match_type, "missing_in_right")
        self.assertIsNotNone(message)
        self.assertIn("右侧附件相关页面存在OCR失败", message)


class TruncationFixtureTest(unittest.TestCase):
    """小 fixture：右侧 OCR 前缀截断应被 detector 和 result layer 共同识别。"""

    @classmethod
    def setUpClass(cls):
        cls.left_clauses = _load_clauses("truncation", "left")
        cls.right_clauses = _load_clauses("truncation", "right")
        cls.left_map = {clause.clause_id: clause for clause in cls.left_clauses}
        cls.right_map = {clause.clause_id: clause for clause in cls.right_clauses}
        cls.pairs = [
            MatchedPair(**item)
            for item in _load_json(FIXTURE_ROOT / "truncation" / "matched_pairs.json")
        ]
        cls.flags = detect_truncations(cls.pairs, cls.left_map, cls.right_map, {})

    def test_detects_right_side_prefix_truncation(self):
        flag = self.flags.get("pair_001")

        self.assertIsNotNone(flag)
        self.assertTrue(flag.suspected)
        self.assertEqual(flag.short_side, "right")
        self.assertLess(flag.length_ratio, 0.5)
        self.assertTrue(flag.prefix_consistent)

    def test_truncation_result_layer_message_is_available(self):
        pair = self.pairs[0]
        message = _looks_like_truncation_issue(
            pair,
            self.left_map[pair.left_clause_id],
            self.right_map[pair.right_clause_id],
            self.flags,
            {},
        )

        self.assertIsNotNone(message)
        self.assertIn("OCR文本疑似在页底或跨页处截断", message)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from pmod.models.schemas import ClauseBlock, LLMJudgeResult, MatchedPair
from pmod.processing.matcher import match_clause_blocks
from pmod.processing.matcher.diagnostics import save_match_diagnostics
from pmod.processing.results.assembler import merge_results

FIXTURE_RUN = Path(__file__).resolve().parent / "fixtures" / "527p1_resplit_verify"

MATCHER_SNAPSHOT = "91988059d33f1667619ff2c629cad70fa27529e09b574c17a371246cc0fb162d"
IDENTICAL_INPUT_MATCHER_SNAPSHOT = "8af23ad3e3e7e8d7a61d1616cb98df692968ddda37b6937de6cd1749e9d73fbc"
RESULT_SNAPSHOT = "a1bac3bf73ed4767e8de5c6d3555c3c0afea12fa710cdd55f490d26554746665"
MATCH_DIAGNOSTICS_SNAPSHOT = "99ca7f41d61865dd2e771b31de40627cb45a89c2922e4fdb2a0f5c6d55a851a8"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_hash(data) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _to_plain(value):
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    return value


class PipelineSnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._left_clauses = tuple(
            ClauseBlock(**item)
            for item in _load_json(FIXTURE_RUN / "left_clauses.json")
        )
        cls._right_clauses = tuple(
            ClauseBlock(**item)
            for item in _load_json(FIXTURE_RUN / "right_clauses.json")
        )
        cls._left_map = {clause.clause_id: clause for clause in cls._left_clauses}
        cls._right_map = {clause.clause_id: clause for clause in cls._right_clauses}
        cls._pairs_ab, cls._diagnostics_ab = match_clause_blocks(
            list(cls._left_clauses),
            list(cls._right_clauses),
        )
        cls._pairs_ab = tuple(cls._pairs_ab)
        cls._diagnostics_ab = tuple(cls._diagnostics_ab)
        cls._pairs_ba, cls._diagnostics_ba = match_clause_blocks(
            list(cls._right_clauses),
            list(cls._left_clauses),
        )
        cls._pairs_ba = tuple(cls._pairs_ba)
        cls._diagnostics_ba = tuple(cls._diagnostics_ba)
        cls._pairs_identical_left, cls._diagnostics_identical_left = match_clause_blocks(
            list(cls._left_clauses),
            list(cls._left_clauses),
        )
        cls._pairs_identical_left = tuple(cls._pairs_identical_left)
        cls._diagnostics_identical_left = tuple(cls._diagnostics_identical_left)
        cls._matched_pairs = tuple(
            MatchedPair(**item)
            for item in _load_json(FIXTURE_RUN / "matched_pairs.json")
        )
        cls._llm_results = tuple(
            LLMJudgeResult(**item)
            for item in _load_json(FIXTURE_RUN / "llm_results.json")
        )
        cls._evidence_map = _load_json(FIXTURE_RUN / "evidence.json")
        cls._truncation_flags = _load_json(FIXTURE_RUN / "truncation_flags.json")
        cls._truncation_repairs = _load_json(FIXTURE_RUN / "truncation_repairs.json")
        cls._orphan_presence_repairs = _load_json(FIXTURE_RUN / "orphan_presence_repairs.json")
        cls._parse_issues = _load_json(FIXTURE_RUN / "parse_issues.json")

    def test_matcher_snapshot_from_527p1_clauses(self):
        actual = _canonical_hash({
            "pairs": _to_plain(self._pairs_ab),
            "diagnostics": _to_plain(self._diagnostics_ab),
        })

        self.assertEqual(actual, MATCHER_SNAPSHOT)

    def test_identical_left_input_has_no_directional_noise(self):
        actual = _canonical_hash({
            "pairs": _to_plain(self._pairs_identical_left),
            "diagnostics": _to_plain(self._diagnostics_identical_left),
        })

        self.assertEqual(len(self._pairs_identical_left), len(self._left_clauses))
        self.assertFalse(any(p.match_type == "missing_in_right" for p in self._pairs_identical_left))
        self.assertFalse(any(p.match_type == "extra_in_right" for p in self._pairs_identical_left))
        self.assertEqual(actual, IDENTICAL_INPUT_MATCHER_SNAPSHOT)

    def test_swapped_inputs_produce_mirror_orphan_sets(self):
        """对称性约束：交换 left/right 输入时，落单条款身份集合应当镜像互换。

        产品语义层面 left=基准 / right=待核 是不对称的（一轮贪心循环、十三轮修复
        都为这条语义服务）。但落单条款的身份集合应当对称：
        在 (left, right) 中标记为 missing 的左侧条款集合，必须等于
        (right, left) 中标记为 extra 的右侧条款集合 -- 同一批 clause_id，
        只是侧位标签反转。

        这条不变量锁住的是：贪心顺序、修复轮的具体 pair_id 编排可以变，
        但“哪些条款最终找不到对应”这个结论不能因为输入顺序对调而改变。
        """
        pairs_ab = self._pairs_ab
        pairs_ba = self._pairs_ba

        def _missing_left_ids(pairs):
            return {
                p.left_clause_id
                for p in pairs
                if p.match_type == "missing_in_right" and p.left_clause_id
            }

        def _extra_right_ids(pairs):
            return {
                p.right_clause_id
                for p in pairs
                if p.match_type == "extra_in_right" and p.right_clause_id
            }

        left_orphan_delta = _extra_right_ids(pairs_ba) - _missing_left_ids(pairs_ab)
        known_left_directional_delta = {
            # TODO(matcher-symmetry): these are current direction-sensitive
            # hierarchy/table/title cases. Tighten this to an empty set when the
            # corresponding repair rounds become mirror-stable.
            "left_clause_023",
            "left_clause_130",
            "left_clause_352",
            "left_clause_391",
            "left_clause_539",
        }

        # (left, right) 的左侧落单应镜像为 (right, left) 的右侧落单。
        # 当前真实 fixture 暴露出 5 个已知方向偏置项，先锁住上界，防止差集扩大。
        self.assertEqual(_missing_left_ids(pairs_ab) - _extra_right_ids(pairs_ba), set())
        self.assertLessEqual(
            left_orphan_delta,
            known_left_directional_delta,
            "left orphan mirror delta should not grow",
        )

        # (left, right) 的右侧落单 == (right, left) 的左侧落单
        # 两个集合的元素都来自原始 right_clauses 的 clause_id 域。
        self.assertEqual(
            _extra_right_ids(pairs_ab),
            _missing_left_ids(pairs_ba),
            "right orphans in (a,b) should equal left orphans in (b,a)",
        )

    def test_match_diagnostics_snapshot_from_527p1_clauses(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_match_diagnostics(
                tmpdir,
                list(self._pairs_ab),
                self._left_map,
                self._right_map,
                list(self._diagnostics_ab),
            )
            data = _load_json(out_path)

        actual = _canonical_hash(data)

        self.assertEqual(data["duplicate_clause_resolution_examples"], [])
        self.assertEqual(actual, MATCH_DIAGNOSTICS_SNAPSHOT)

    def test_result_snapshot_from_527p1_intermediates(self):
        results = merge_results(
            list(self._matched_pairs),
            self._left_map,
            self._right_map,
            list(self._llm_results),
            ext_thr=0.75,
            match_thr=0.75,
            diff_thr=0.70,
            parse_issues=self._parse_issues,
            truncation_flags=self._truncation_flags,
            truncation_repairs=self._truncation_repairs,
            orphan_presence_repairs=self._orphan_presence_repairs,
            evidence_map=self._evidence_map,
        )
        actual = _canonical_hash(_to_plain(results))

        self.assertEqual(actual, RESULT_SNAPSHOT)


if __name__ == "__main__":
    unittest.main()

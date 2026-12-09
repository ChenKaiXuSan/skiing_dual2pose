"""Regression tests for the native-output comparison table."""
from __future__ import annotations

import unittest

from dual2pose.eval.evaluate_native_output_comparison import METHOD_IDS
from dual2pose.eval.render_native_output_table import EXPECTED_ROW_LABELS, render_native_output_table


def fixture_report(unavailable: str | None = None):
    methods = {}
    for index, method in enumerate(METHOD_IDS):
        value = 0.1 + index * 0.001
        methods[method] = {
            "status": "measured",
            "mpjpe": value,
            "pa_mpjpe": value / 2,
            "acceleration_error": value / 4,
        }
    if unavailable:
        methods[unavailable] = {
            "status": "unavailable",
            "reason": "no supplied frame mapping",
            "mpjpe": None,
            "pa_mpjpe": None,
            "acceleration_error": None,
        }
    return {"unity": {"methods": methods}, "ski": {"methods": methods}}


class NativeOutputTableTest(unittest.TestCase):
    def test_contains_all_native_rows_in_declared_order(self) -> None:
        tex = render_native_output_table(fixture_report())
        offsets = [tex.index(label) for label in EXPECTED_ROW_LABELS]
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(len(offsets), 16)

    def test_has_all_three_metrics_for_both_datasets(self) -> None:
        tex = render_native_output_table(fixture_report())
        self.assertEqual(tex.count("MPJPE"), 4)
        self.assertGreaterEqual(tex.count("Accel."), 2)
        self.assertIn("Unity", tex)
        self.assertIn("Ski-PTZ-Pose", tex)

    def test_unavailable_cells_render_as_double_dash(self) -> None:
        tex = render_native_output_table(fixture_report("metapose_native"))
        self.assertIn("--", tex)
        self.assertNotIn("nan", tex.lower())

    def test_diagnostic_unaligned_average_is_never_bold(self) -> None:
        row = next(
            line
            for line in render_native_output_table(fixture_report()).splitlines()
            if "Unaligned native average" in line
        )
        self.assertNotIn("\\textbf", row)


if __name__ == "__main__":
    unittest.main()

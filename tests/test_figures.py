"""Offline regression checks for reported cutoffs and archived figures."""

import contextlib
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import analyze
import build_figures as figures


class FigureChecks(unittest.TestCase):
    def test_percent_keeps_zero_distinct_from_small_positive_values(self):
        cases = [(0, "0.0%"), (0.045, "<0.1%"), (0.1, "0.1%"), (100, "100.0%")]
        for value, label in cases:
            with self.subTest(value=value):
                self.assertEqual(figures.percent(value), label)

    def test_five_point_cutoff_is_inclusive_and_paired_by_start(self):
        # With FP = FN, F1 in points equals the true positive count divided by ten.
        rows = ["cohort,start,model,condition,tp4,fp4,fn4"]
        for start, dense, expert in [(1, 950, 951), (2, 951, 949)]:
            for model, tp in [("dense", dense), ("moe", expert)]:
                rows.append(f"1,{start},{model},clean,1000,0,0")
                rows.append(f"1,{start},{model},proxy,{tp},{1000-tp},{1000-tp}")
        data = {"matched_fits.csv": "\n".join(rows).encode()}
        self.assertEqual(
            figures.start_categories(data),
            {(1, 1): (True, False), (1, 2): (False, True)},
        )

    def test_frozen_counts_and_figures(self):
        data = analyze.verified_inputs()
        categories = figures.start_categories(data)
        self.assertEqual(
            Counter(categories.values()),
            {(True, True): 11, (True, False): 4, (False, True): 3, (False, False): 62},
        )
        self.assertEqual(
            figures.network_chart(analyze.network_results(data)),
            (figures.OUT / "network.svg").read_bytes(),
        )
        self.assertEqual(
            figures.matched_chart(analyze.matched_results(data), categories),
            (figures.OUT / "matched.svg").read_bytes(),
        )

    def test_check_leaves_stale_output_intact_until_explicit_write(self):
        def run(option):
            err = io.StringIO()
            with patch.object(sys, "argv", ["build_figures.py", option]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                    return figures.main(), err.getvalue()

        with tempfile.TemporaryDirectory() as folder, patch.object(figures, "OUT", Path(folder)):
            self.assertEqual(run("--check")[0], 2)
            self.assertEqual(run("--write"), (0, ""))
            chart = figures.OUT / "matched.svg"
            chart.write_bytes(b"stale")
            result, error = run("--check")
            self.assertEqual(result, 2)
            self.assertIn("figure_error", error)
            self.assertEqual(chart.read_bytes(), b"stale")
            self.assertEqual(run("--write"), (0, ""))
            self.assertEqual(run("--check"), (0, ""))

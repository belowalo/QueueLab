"""Synthetic grid, cohort, missingness and alias checks."""
import unittest

import numpy as np
import pandas as pd

from sweep import ALIAS, CASES, score_pair, verify_lag
from scenarios import MS, midnight_ns
from queuelab.warsaw_targets import grid, STEP_NS


class SweepTests(unittest.TestCase):
    def test_all_cases_and_cutoff_aliases(self):
        self.assertEqual(len({case.name for case in CASES}), 13)
        day = "20170102"
        times = [grid(day).start - STEP_NS, *grid(day)[:-1]]
        anchor = midnight_ns(day)
        by_case = {case.name: [case.cutoff(t, anchor) for t in times] for case in CASES}
        for name, baseline in ALIAS.items():
            self.assertEqual(by_case[name], by_case[baseline])
        for case in CASES:
            lags = {t - cutoff for t, cutoff in zip(times, by_case[case.name], strict=True)}
            self.assertEqual(lags, {(case.period_ms // 2 if case.phase_ms else case.period_ms) * MS})

    def test_lag_rejects_unshifted_flow(self):
        index = pd.MultiIndex.from_tuples([("20170102", 10**12, "ask")],
                                         names=["day", "t_ns", "side"])
        meta = pd.DataFrame({"source_cutoff_ns": [10**12 - 10 * MS],
                             "flow_cutoff_ns": [10**12 - STEP_NS]}, index=index)
        with self.assertRaisesRegex(ValueError, "flow cutoff"):
            verify_lag(meta, CASES[1])

    def test_pairwise_missingness_and_common_grid(self):
        keys = pd.Index(["a", "b", "c", "d", "e"])
        truth = pd.Series([1, 0, 1, np.nan, 0], index=keys)
        clean = pd.Series([0.75, 0.25, np.nan, 0.1, 0.25], index=keys)
        other = pd.Series([0.5, np.nan, 0.5, 0.7, 0.5], index=keys)
        stats, losses = score_pair(truth, clean, other)
        self.assertEqual(list(losses.index), ["a", "e"])
        self.assertEqual(stats["paired"], 2)
        self.assertEqual(stats["delay_harm"], 0.1875)
        self.assertEqual(stats["positives"], 1)
        shared = pd.Series([True, True, False, False, False], index=keys)
        restricted, _ = score_pair(truth, clean, other, shared)
        self.assertEqual(restricted["paired"], 1)
        empty, losses = score_pair(truth, clean, other, ~pd.Series(True, index=keys))
        self.assertIsNone(empty["brier"])
        self.assertTrue(losses.empty)

    def test_pair_rejects_misaligned_or_duplicate_keys(self):
        correct = pd.Series([0.0, 0.5], index=["a", "b"])
        bad_order = correct.iloc[::-1]
        with self.assertRaises(AssertionError):
            score_pair(correct, correct, bad_order)
        duplicate = pd.Series([0.0, 0.5], index=["a", "a"])
        with self.assertRaises(ValueError):
            score_pair(duplicate, duplicate, duplicate)


if __name__ == "__main__":
    unittest.main()


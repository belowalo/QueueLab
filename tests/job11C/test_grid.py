import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/11C"))
from verify_grid import tally, check


class GridTests(unittest.TestCase):
    def test_score_and_edge_bins(self):
        metrics = tally([0, 1, 1, 0], [0, .1, 1, .99])
        self.assertAlmostEqual(metrics["brier"], (.81 + .9801) / 4)
        self.assertAlmostEqual(metrics["calibration_gap"], .09 / 4)
        self.assertEqual([(b["lower"], b["n"]) for b in metrics["bins"]],
                         [(0, 1), (.1, 1), (.9, 2)])
        check(metrics, tally([0, 1, 1, 0], [0, .1, 1, .99]))

    def test_reject_invalid_or_unpaired_values(self):
        for y, p in (([], []), ([0], []), ([2], [.4]), ([1], [float("nan")]), ([0], [1.1])):
            with self.assertRaises(ValueError):
                tally(y, p)

    def test_checker_rejects_tampered_bins(self):
        original = tally([0, 1], [.2, .8])
        tampered = tally([0, 1], [.2, .8])
        tampered["bins"][1]["rate"] = .75
        with self.assertRaises(AssertionError):
            check(original, tampered)

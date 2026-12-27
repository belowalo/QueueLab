"""Synthetic and receipt checks for the Warsaw numerical reproduction gate."""
from math import nextafter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/09A"))
from compare import (PROBABILITY_ATOL, brier_gains, compare_probabilities, compare_scores,
                     indexed_rows, keyed_scores, probabilities, scores)
from reproduce import RUN, stage_changes
from worker import validate_platform


class ReproducibilityTests(unittest.TestCase):
    def test_probability_gate_uses_exact_frozen_boundary(self):
        key = ("20170105", 12, "ask")
        original = {key: {"aggregate": 0.0}}
        edge = {key: {"aggregate": 1e-12}}
        over = {key: {"aggregate": nextafter(1e-12, 1.0)}}
        self.assertEqual(PROBABILITY_ATOL, 1e-12)
        self.assertTrue(compare_probabilities(original, edge)["passes"])
        observed = compare_probabilities(original, over)
        self.assertFalse(observed["passes"])
        self.assertEqual(observed["above_tolerance"], 1)
        self.assertEqual(observed["worst"]["key"], key)

    def test_key_order_does_not_change_probability_or_score_results(self):
        a, b = ("20170105", 10, "ask"), ("20170105", 10, "bid")
        forward = {a: {"aggregate": .8}, b: {"aggregate": .1}}
        reverse = {b: forward[b], a: forward[a]}
        truth = {b: "0", a: "1"}
        self.assertEqual(compare_probabilities(forward, reverse)["max_abs"], 0.0)
        self.assertEqual(keyed_scores(forward, truth), keyed_scores(reverse, truth))
        with self.assertRaisesRegex(ValueError, "Unpaired prediction keys"):
            compare_probabilities(forward, {a: forward[a]})
        with self.assertRaisesRegex(ValueError, "Unpaired view columns"):
            compare_probabilities({a: forward[a]}, {a: {"different": .8}})
        with self.assertRaisesRegex(ValueError, "Unpaired or nonbinary label"):
            keyed_scores(forward, {a: "1"})

    def test_malformed_prediction_files_are_rejected(self):
        header = "day,t_ns,side,aggregate\n"
        with TemporaryDirectory(prefix="synthetic-", dir=RUN) as directory:
            path = Path(directory) / "synthetic.csv"
            path.write_text(header + "20170105,10,bid,.2\n20170105,10,bid,.8\n")
            with self.assertRaisesRegex(ValueError, "Duplicate key"):
                indexed_rows(path)
            path.write_text(header + "20170105,10,bid,nan\n")
            with self.assertRaisesRegex(ValueError, "Invalid probability"):
                probabilities(path, {"aggregate": "aggregate"})

    def test_small_brier_error_cannot_enable_probability_parity(self):
        a, b = ("20170105", 10, "ask"), ("20170105", 10, "bid")
        ref = {a: {"aggregate": .8}, b: {"aggregate": .3}}
        drift = {a: {"aggregate": .8 + 5e-10}, b: {"aggregate": .3}}
        labels = {a: "1", b: "0"}
        probability_result = compare_probabilities(ref, drift)
        metric_result = compare_scores(keyed_scores(ref, labels), keyed_scores(drift, labels))
        self.assertFalse(probability_result["passes"])
        self.assertTrue(metric_result["passes_historical_brier_check"])

    def test_scores_preserve_fixed_bands_tied_ap_and_gain_sign(self):
        outcome = scores([1, 0, 1, 0], [.8, .8, .6, .1])
        self.assertAlmostEqual(outcome["brier"], .2125)
        self.assertAlmostEqual(outcome["ap"], .25 + 1 / 3)
        self.assertEqual(outcome["bands"][.8], {"n": 2, "predicted": .8, "observed": .5})
        gain = brier_gains({("d1", "aggregate_with_count"): {"brier": .1},
                            ("d1", "order_aware"): {"brier": .2},
                            ("d2", "aggregate_with_count"): {"brier": .2},
                            ("d2", "order_aware"): {"brier": .25}})
        self.assertAlmostEqual(gain["aggregate_with_count"], -.075)

    def test_runtime_limits_are_checked_from_loaded_libraries(self):
        manifest = {
            "python": "3.13.14", "implementation": "CPython", "platform": "Windows-11",
            "pointer_bits": 64, "machine": "AMD64",
            "loaded_pools": [{"user_api": "blas", "num_threads": 1}, {"user_api": "blas", "num_threads": 2},
                             {"user_api": "openmp", "num_threads": 1}],
        }
        with self.assertRaisesRegex(RuntimeError, "blas thread limit mismatch"):
            validate_platform(manifest, 1, 1)
        manifest["loaded_pools"][1]["num_threads"] = 1
        validate_platform(manifest, 1, 1)

    def test_stage_hashes_localize_coefficient_only_drift(self):
        stages = {"oriented_data": {"sha256": "oriented"}}
        fit = {"matrix": "x", "target": "y", "coefficients_intercept": "fit-A", "iterations": 81}
        left = {"stages": stages, "solver": [fit]}
        right = {"stages": stages, "solver": [dict(fit, coefficients_intercept="fit-B")]}
        self.assertEqual(stage_changes(left, right), {
            "oriented_hash_equal": True, "changed_matrix_fits": [], "changed_target_fits": [],
            "changed_coefficient_fits": [0], "changed_iteration_fits": [],
        })


if __name__ == "__main__":
    unittest.main()

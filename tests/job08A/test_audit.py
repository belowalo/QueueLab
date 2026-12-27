"""Synthetic negative controls for Warsaw score and chronology verification."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/08A"))
from audit import (DAYS, FULL, KEY, RUN, fit_prefix, frozen_keys, gains,
                   keyed_labels, load_baseline, probability_scores, reflected, unique)
from verify_prefix_reports import report_prefixes


def record(day="20170102", timestamp="5", side="bid", label="0"):
    return dict(day=day, t_ns=timestamp, side=side, depth_loss=label)


class ScoreAuditTests(unittest.TestCase):
    def test_key_join_is_invariant_under_permutation(self):
        rows = [record(timestamp=str(i), label=str(i % 2)) for i in range(12)]
        permuted = list(rows)
        random.Random(11).shuffle(permuted)
        self.assertNotEqual(rows, permuted)
        self.assertEqual(keyed_labels(rows, rows), keyed_labels(rows, permuted))

    def test_duplicate_and_unpaired_ids_fail_both_implementations(self):
        rows = [record(timestamp=str(i)) for i in range(2)]
        native = load_baseline()
        for features, labels, message in (
            ([*rows, rows[-1]], rows, "duplicate"),
            (rows, [*rows, rows[-1]], "duplicate"),
            (rows, rows[:1], "unpaired"),
            (rows[:1], rows, "unpaired"),
        ):
            with self.subTest(message=message, features=len(features), labels=len(labels)):
                with self.assertRaisesRegex(ValueError, message):
                    keyed_labels(features, labels)
                left = pd.DataFrame(features).drop(columns="depth_loss")
                with self.assertRaisesRegex(ValueError, "not a one-to-one|Unpaired keys"):
                    native.aligned(left, pd.DataFrame(labels))
        with self.assertRaisesRegex(ValueError, "predictions: duplicate"):
            unique([rows[0], rows[0]], "predictions")

    def test_asymmetric_book_checks_reflection_and_keeps_missing_values(self):
        row = dict(bid_1_price="99", bid_2_price="97", ask_1_price="105", ask_2_price="109",
                   bid_1_size="15", ask_1_size="30", bid_1_count="2", ask_1_count="7",
                   bid_1_net_flow="-4", ask_1_net_flow="5", imbalance_l1="-0.333333333333",
                   bid_1_age_mean_s="", ask_1_age_mean_s="8")
        columns = ("bid_1_price", "bid_2_price", "ask_1_price", "ask_2_price", "bid_1_size",
                   "ask_1_size", "bid_1_count", "ask_1_count", "bid_1_net_flow", "ask_1_net_flow",
                   "imbalance_l1", "bid_1_age_mean_s", "ask_1_age_mean_s")
        np.testing.assert_allclose(reflected(row, "bid", columns),
                                   [0, 0, -2, 6, 10, 15, 30, 2, 7, -4, 5, -0.333333333333, np.nan, 8])
        np.testing.assert_allclose(reflected(row, "ask", columns),
                                   [1, 0, -4, 6, 8, 30, 15, 7, 2, 5, -4, 0.333333333333, 8, np.nan])

    def test_scores_calibration_sign_and_tied_average_precision(self):
        metrics = probability_scores([1, 0, 1, 0], [.8, .8, .6, .1])
        self.assertAlmostEqual(metrics["brier"], .85 / 4)
        self.assertAlmostEqual(metrics["ap"], .25 + 1 / 3)
        self.assertEqual(metrics["bands"][-1], {"lower": .8, "n": 2, "predicted": .8, "observed": .5})
        self.assertEqual(probability_scores([0, 1], [0., 1.])["bands"][-1]["lower"], .9)
        fold = {"metrics": {name: {"brier": value} for name, value in
                            zip(("aggregate", "aggregate_with_count", "order_aware"), (.2, .1, .3))}}
        other = {"metrics": {name: {"brier": value} for name, value in
                             zip(("aggregate", "aggregate_with_count", "order_aware"), (.4, .3, .1))}}
        self.assertAlmostEqual(gains({"small": fold, "large": other})["aggregate"], .1)
        self.assertAlmostEqual(gains({"small": fold, "large": other})["aggregate_with_count"], 0)
        self.assertLess(gains({"single": fold})["aggregate_with_count"], 0)

    def test_probability_validation_rejects_out_of_range_and_nan(self):
        for probability in (-.1, 1.1, float("nan")):
            with self.subTest(probability=probability), self.assertRaisesRegex(ValueError, "probability"):
                probability_scores([0, 1], [.4, probability])

    def test_train_only_fit_ignores_future_and_other_holdout_rows(self):
        x = np.array([[0., np.nan], [1., 2.], [4., 3.], [5., np.nan],
                      [np.nan, 4.], [2., 2.], [8., 100.]])
        y = np.array([0, 0, 1, 1, 0, 1, 1])
        dates = np.array([DAYS[0]] * 4 + [DAYS[3]] * 2 + [DAYS[4]])
        expected, _ = fit_prefix(x, y, dates, DAYS[3])
        modified = x.copy()
        modified[5:] = [[2000., 2000.], [9000., 9000.]]
        changed_y = y.copy()
        changed_y[4:] = 1 - changed_y[4:]
        observed, _ = fit_prefix(modified, changed_y, dates, DAYS[3])
        self.assertEqual(expected[0], observed[0])
        self.assertNotEqual(expected[1], observed[1])
        contaminated_dates = dates.copy()
        contaminated_dates[-1] = DAYS[0]
        bad_before, _ = fit_prefix(x, y, contaminated_dates, DAYS[3])
        bad_after, _ = fit_prefix(modified, changed_y, contaminated_dates, DAYS[3])
        self.assertGreater(abs(bad_before[0] - bad_after[0]), .01)

    def test_empty_training_column_imputes_zero_even_if_populated_in_test(self):
        y = np.array([0, 0, 1, 1, 1, 0])
        dates = np.array([DAYS[0]] * 4 + [DAYS[3]] * 2)
        x = np.array([[0., np.nan], [1., np.nan], [4., np.nan], [5., np.nan],
                      [3., 400.], [3., -400.]])
        values, info = fit_prefix(x, y, dates, DAYS[3])
        self.assertEqual(info["all_missing_train_columns"], 1)
        self.assertEqual(values[0], values[1])

    def test_latest_reports_exclude_ties_and_reset_in_its_own_prefix(self):
        def event(time, total, count, side=1, action=b'A'):
            return (0, time, 0, 0, 1, 100, total, 1, 1, count, side, b'2', action, 2)

        rows = [event(1, 7, 1), event(2, 3, 1), event(2, 5, 1, side=5), event(4, 0, 0, action=b'F')]
        comparisons = [(state["bid"].copy(), state["ask"].copy())
                       for state in report_prefixes(rows, [1, 2, 3, 4, 5])]
        self.assertEqual(comparisons, [
            ({}, {}), ({10000: (7, 1)}, {}), ({10000: (3, 1)}, {10000: (5, 1)}),
            ({10000: (3, 1)}, {10000: (5, 1)}), ({}, {}),
        ])

    def test_native_pipeline_receives_only_prior_sessions(self):
        """Canary day marks the rows offered to imputer, scaler and estimator."""
        native = load_baseline()
        keys = list(frozen_keys())
        frame = pd.DataFrame(2.0, columns=FULL, index=range(len(keys)))
        for index, name in enumerate(KEY):
            frame[name] = [key[index] for key in keys]
        frame["spread"] = [10 + DAYS.index(key[0]) for key in keys]
        labels = frame[list(KEY)].copy()
        labels["depth_loss"] = np.arange(len(keys)) % 2
        fit_day_marks = []
        test_day_marks = []

        class PipelineSpy:
            def fit(self, inputs, target):
                fit_day_marks.append((len(target), sorted(set(inputs["spread"]))))

            def predict_proba(self, inputs):
                test_day_marks.append((len(inputs), sorted(set(inputs["spread"]))))
                return np.full((len(inputs), 2), .5)

        def spy(imputer, scaler, estimator):
            self.assertEqual(imputer.strategy, "median")
            self.assertTrue(scaler.with_mean and scaler.with_std)
            self.assertEqual((estimator.C, estimator.solver, estimator.max_iter), (1, "lbfgs", 2000))
            return PipelineSpy()

        with TemporaryDirectory(prefix="synthetic-", dir=RUN) as name:
            directory = Path(name)
            hashes = {}
            for input_name in ("features.csv", "labels.csv"):
                payload = input_name.encode()
                (directory / input_name).write_bytes(payload)
                hashes[input_name] = sha256(payload).hexdigest()
            (directory / "manifest.json").write_text(json.dumps({
                "file_sha256": hashes, "source": "Invented synthetic controls"
            }), encoding="utf-8")
            with patch.object(native, "make_pipeline", side_effect=spy), patch.object(
                native.pd, "read_csv", side_effect=[frame, labels]
            ), redirect_stdout(io.StringIO()):
                native.score(directory, directory / "synthetic-output")
        self.assertEqual(fit_day_marks, [
            (1200 * index, list(range(10, 10 + index)))
            for index in (3, 4, 5) for _ in range(3)
        ])
        self.assertEqual(test_day_marks, [(1200, [10 + index]) for index in (3, 4, 5) for _ in range(3)])


if __name__ == "__main__":
    unittest.main()

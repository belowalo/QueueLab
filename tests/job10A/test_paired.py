"""Synthetic controls for pairing, censoring, shared tuning and calibration."""
import os
from collections import Counter
from math import fsum, log
from pathlib import Path
import random
import sys
import unittest

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/10A"))

import numpy as np
from scipy.special import logit

from draft_models import (CANDIDATE_C, STEP_NS, Features, Fold, date_weights, fit_intercept,
                          fit_reference_pair, training_block_placebo)
from paired_eval import (Key, Outcome, Prediction, circular_slot_interval, matched_quote_errors,
                         pair_predictions, paired_report, risk_coverage, scores)


def key(day, n, side="bid"):
    return Key("FIXTURE", f"2099{day:04}", (day * 1000 + n) * STEP_NS, side)


def forecasts(keys, probabilities):
    return [Prediction(k, p) for k, p in zip(keys, probabilities, strict=True)]


def toy_blocks():
    rng = np.random.default_rng(71)
    records = []
    folds = []
    for day, role in ((1, "train"), (2, "train"), (4, "tune"), (6, "calibrate"), (8, "holdout")):
        targets = []
        for i in range(32 if day != 1 else 20):
            k = key(day, i, "ask" if i % 2 else "bid")
            target = i % 4 // 2
            signal = target + rng.normal(scale=.8)
            spread = signal + rng.normal(scale=.4)
            targets.append(Outcome(k, target))
            records.append(Features(k, (spread, float(i % 2)), (signal if i % 7 else None,)))
        folds.append(Fold(role, tuple(targets)))
    return Fold("train", folds[0].outcomes + folds[1].outcomes), *folds[2:], records


class PairedEvaluationTests(unittest.TestCase):
    def test_permuted_labels_and_prediction_order_have_identical_result(self):
        keys = [key(day, n) for day in (1, 2) for n in range(4)]
        labels = [Outcome(k, i % 2, better_quote=i % 3 == 0) for i, k in enumerate(keys)]
        ref = forecasts(keys, [.2] * len(keys))
        full = forecasts(keys, [.1, .9] * 4)
        expected = paired_report(pair_predictions(labels, ref, full))
        random.Random(42).shuffle(labels)
        self.assertEqual(expected, paired_report(pair_predictions(labels, reversed(ref), reversed(full))))
        self.assertGreater(expected["equal_date_brier_gain"], 0)
        self.assertEqual(len(expected["leave_one_date_out"]), 2)

    def test_unpaired_duplicate_and_nonfinite_inputs_fail_closed(self):
        keys = [key(1, i) for i in range(2)]
        labels = [Outcome(k, i) for i, k in enumerate(keys)]
        p = forecasts(keys, [.1, .8])
        for reference, candidate, message in (
            (p[:1], p, "Unpaired"), (p, p[:1], "Unpaired"),
            ([*p, p[-1]], p, "duplicate"), (p, [p[0], Prediction(keys[1], np.nan)], "Invalid probability"),
            (p, [p[0], Prediction(keys[1], None)], "needs a reason"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                pair_predictions(labels, reference, candidate)

    def test_censoring_preserves_scheduled_denominator_and_masks_whole_date(self):
        keys = [key(1, 0), key(1, 1), key(1, 2), key(2, 0), key(2, 1)]
        outcomes = [Outcome(keys[0], 1), Outcome(keys[1], None, unknown_reason="reset"),
                    Outcome(keys[2], 0), Outcome(keys[3], 0), Outcome(keys[4], 1)]
        a = forecasts(keys, [.8, .9, .4, .1, .6])
        b = [*a[:2], Prediction(keys[2], None, "unavailable_feed"), *a[3:]]
        paired = pair_predictions(outcomes, a, b, minimum_per_date=2)
        data = paired_report(paired)
        first, second = sorted(data["coverage"])
        info = data["coverage"][first]
        self.assertEqual((info["scheduled"], info["known"], info["paired"]), (3, 2, 1))
        self.assertEqual(info["censored_reasons"], Counter(reset=1))
        self.assertEqual(info["candidate_unavailable_reasons"], Counter(unavailable_feed=1))
        self.assertEqual(list(data["daily"]), [second])
        self.assertEqual(data["daily"][second]["candidate"]["n"], 2)
        with self.assertRaisesRegex(ValueError, "Missing prediction on known outcome"):
            pair_predictions(outcomes, a, b, require_known_predictions=True)

    def test_date_weights_and_single_class_scores(self):
        keys = [key(1, 0), key(2, 0), key(2, 1), key(2, 2)]
        labels = [Outcome(k, 0) for k in keys]
        ref = forecasts(keys, [.9, .2, .2, .2])
        cand = forecasts(keys, [.1, .8, .8, .8])
        doc = paired_report(pair_predictions(labels, ref, cand))
        self.assertAlmostEqual(doc["equal_date_brier_gain"], (.8 - .6) / 2)
        self.assertIsNone(doc["equal_date_scores"]["candidate"]["average_precision"])
        np.testing.assert_allclose(date_weights(keys), [2, 2/3, 2/3, 2/3])

    def test_fixed_bands_tied_ap_and_matched_risk(self):
        observed = scores([1, 0, 1, 0], [.8, .8, .6, .1])
        self.assertAlmostEqual(observed["average_precision"], .25 + 1/3)
        self.assertAlmostEqual(observed["brier"], .2125)
        keys = [key(1, n) for n in range(4)]
        y = [Outcome(k, n % 2) for n, k in enumerate(keys)]
        paired = pair_predictions(y, forecasts(keys, [.7, .3, .6, .4]), forecasts(keys, [.4, .9, .1, .1]))
        retained = risk_coverage(paired, [.25], anchor="reference")[0]
        self.assertEqual((retained["n"], retained["actual"], retained["positive"]), (2, .5, 1))
        self.assertAlmostEqual(retained["candidate_brier"], (.4 ** 2 + .1 ** 2) / 2)

    def test_quote_flags_group_matched_false_alarms_without_changing_outcome(self):
        keys = [key(1, n) for n in range(4)]
        labels = [Outcome(k, i % 2, i < 2) for i, k in enumerate(keys)]
        a = forecasts(keys, [.7, .8, .3, .2])
        b = forecasts(keys, [.4, .9, .6, .2])
        parts = matched_quote_errors(pair_predictions(labels, a, b))
        self.assertEqual(parts[0]["quote_group"], "improved")
        self.assertEqual(parts[0]["reference_false_positive"], 1)
        self.assertEqual(parts[0]["candidate_false_positive"], 0)
        self.assertEqual(sum(part["n"] for part in parts), 4)

    def test_circular_slot_bootstrap_matches_direct_sampler_and_retains_missing(self):
        slots = [None if i % 7 == 0 else (i - 29) / 1000 for i in range(60)]
        rng = np.random.default_rng(91703)
        values = []
        for _ in range(137):
            sample = [slots[(start + j) % 60] for start in rng.integers(60, size=12) for j in range(5)]
            known = [x for x in sample if x is not None]
            values.append(fsum(known) / len(known))
        observed = circular_slot_interval(slots, draws=137)
        np.testing.assert_allclose([observed["lower"], observed["upper"]], np.quantile(values, [.025, .975]))
        self.assertEqual(observed["usable_slots"], 51)
        sparse = circular_slot_interval([None] * 59 + [4.], draws=50, block_length=10, confidence=.9875)
        self.assertEqual((sparse["lower"], sparse["upper"]), (4., 4.))
        self.assertGreater(sparse["redrawn"], 0)


class DraftModelTests(unittest.TestCase):
    def test_calibration_uses_equal_dates_clipping_and_role(self):
        keys = [key(1, 0), key(2, 0), key(2, 1), key(2, 2)]
        outcomes = tuple(Outcome(k, int(i == 0)) for i, k in enumerate(keys))
        p = forecasts(keys, [.2] * 4)
        fitted = fit_intercept(Fold("calibrate", outcomes), reversed(p))
        self.assertAlmostEqual(fitted.intercept, log(4))
        np.testing.assert_allclose(fitted.transform([.2]), [.5])
        extreme = fitted.transform([0, 1])
        np.testing.assert_allclose(logit(extreme) - logit([1e-6, 1 - 1e-6]), [log(4)] * 2, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "Expected calibrate role"):
            fit_intercept(Fold("holdout", outcomes), p)
        with self.assertRaisesRegex(ValueError, "Unpaired calibration"):
            fit_intercept(Fold("calibrate", outcomes), p[:2])
        with self.assertRaisesRegex(ValueError, "both labels"):
            fit_intercept(Fold("calibrate", tuple(Outcome(k, 0) for k in keys)), p)

    def test_reference_pair_is_disjoint_and_pure_at_evaluation(self):
        train, tune, calibration, held, records = toy_blocks()
        fitting_keys = {row.key for block in (train, tune, calibration) for row in block.outcomes}
        fitted = fit_reference_pair(train, tune, calibration, (r for r in records if r.key in fitting_keys))
        held_rows = [r for r in records if r.key not in fitting_keys]
        y = {outcome.key: outcome.depth_loss for outcome in held.outcomes}
        forecast = fitted.predict(reversed(held_rows))
        self.assertEqual(forecast, fitted.predict(held_rows))
        self.assertEqual(set(forecast), {"count", "full"})
        self.assertEqual(set(fitted.tuning_brier), set(CANDIDATE_C))
        self.assertEqual(fitted.selected_c, min(c for c in CANDIDATE_C
                                               if fitted.tuning_brier[c] <= min(fitted.tuning_brier.values()) + 1e-8))
        for arm in forecast:
            self.assertEqual({p.key for p in forecast[arm]["raw"]}, y.keys())
            self.assertTrue(all(0 < p.probability < 1 for p in forecast[arm]["calibrated"]))
        fitted_train = [r for r in records if r.key in {item.key for item in train.outcomes}]
        expected_median = np.median([r.count[0] for r in fitted_train])
        self.assertAlmostEqual(fitted.models[0].steps[0][1].statistics_[0], expected_median)
        with self.assertRaisesRegex(ValueError, "overlap or precede"):
            fitted.predict([fitted_train[0]])
        with self.assertRaisesRegex(ValueError, "only train/tune/calibrate"):
            fit_reference_pair(train, tune, calibration, records)
        with self.assertRaisesRegex(ValueError, "Expected calibrate role"):
            fit_reference_pair(train, tune, held, records)
        with self.assertRaisesRegex(ValueError, "Roles overlap"):
            fit_reference_pair(train, tune, Fold("calibrate", tune.outcomes), records)
        near = Key("FIXTURE", "20990003", max(row.key.t_ns for row in train.outcomes) + STEP_NS, "ask")
        with self.assertRaisesRegex(ValueError, "windows overlap"):
            fit_reference_pair(train, Fold("tune", (Outcome(near, 0),)), calibration, records)

    def test_block_placebo_moves_only_joint_extras_on_paired_training_dates(self):
        keys = [key(day, i, side) for day in (1, 2) for i in range(8) for side in ("ask", "bid")]
        train = Fold("train", tuple(Outcome(k, i % 2) for i, k in enumerate(keys)))
        originals = [Features(k, (i / 10,), (float(i), float(-i))) for i, k in enumerate(keys)]
        transformed = training_block_placebo(train, reversed(originals), 17, times_per_block=2)
        self.assertEqual(transformed, training_block_placebo(train, originals, 17, times_per_block=2))
        self.assertEqual([(r.key, r.count) for r in originals], [(r.key, r.count) for r in transformed])
        self.assertNotEqual(originals, list(transformed))
        donor = {r.extras: r.key for r in originals}
        for i in range(0, len(transformed), 4):
            block = transformed[i:i+4]
            sourced = [donor[r.extras] for r in block]
            self.assertTrue(all(r.key.session == k.session and r.key.side == k.side
                                for r, k in zip(block, sourced, strict=True)))
            self.assertEqual([item.t_ns - sourced[0].t_ns for item in sourced], [0, 0, STEP_NS, STEP_NS])
        with self.assertRaisesRegex(ValueError, "Expected train role"):
            training_block_placebo(Fold("tune", train.outcomes), originals, 17)
        with self.assertRaisesRegex(ValueError, "only the training"):
            training_block_placebo(train, originals[:-1], 17)


if __name__ == "__main__":
    unittest.main()

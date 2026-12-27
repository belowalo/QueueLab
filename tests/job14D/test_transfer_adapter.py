"""14D · generated prefix, paired scoring and source-pool checks only."""

from collections import Counter
from dataclasses import replace
from itertools import islice
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/14D"))
import transfer as study
sys.path.pop(0)

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits


def generated(split, stage, stock, date_number=0, n=8):
    day = split.roles[stage][date_number]
    keys = islice(split.grid(stock, day, stage), n)
    return [
        study.prior.Row(key, key[2] - 1, key[2] + study.prior.STEP,
                        (i / 8, np.log1p(30 + i), 0.1 * i, 0.1, np.log1p(5), int(key[3] == "bid")),
                        None if stage == "holdout" else i % 2, True)
        for i, key in enumerate(keys)
    ]


class AdapterChecks(unittest.TestCase):
    def setUp(self):
        self.split = study.Split()
        self.primary = study.SOURCES[:1]

    def test_schema_reflection_and_units(self):
        sample = {name: np.array([3., 3.]) for name in study.COUNT_FIELDS[1:]}
        sample["bid_1_price"] = np.array([100., 100.])
        sample["ask_1_price"] = np.array([103., 103.])
        sample["bid_1_net_flow"] = np.array([-3., -3.])
        sample["ask_1_net_flow"] = np.array([0., 0.])
        sample["ask_1_count"] = np.array([2., 2.])
        sample["imbalance_l1"] = np.array([0.25, 0.25])
        matrix = study.normalize(sample, [False, True])
        fields = [*study.COUNT_FIELDS[1:], "is_ask"]
        self.assertEqual(matrix.shape, (2, 44))
        np.testing.assert_allclose(matrix[:, fields.index("spread")], [300, 30_000 / 103])
        np.testing.assert_allclose(matrix[:, fields.index("imbalance_l1")], [.25, -.25])
        np.testing.assert_allclose(matrix[:, fields.index("bid_1_price")], [0, 0])
        np.testing.assert_allclose(matrix[:, fields.index("bid_1_net_flow")], [-np.log1p(3), 0])
        np.testing.assert_allclose(matrix[:, fields.index("bid_1_count")], np.log1p([3, 2]))
        np.testing.assert_allclose(matrix[:, -1], [0, 1])
        with self.assertRaises(ValueError):
            study.normalize({**sample, "target_label": np.zeros(2)}, [True, False])
        with self.assertRaises(ValueError):
            study.normalize({**sample, "bid_1_count": np.array([-1., 0.])}, [False, True])

    def test_weighted_imputation_and_unscaled_side(self):
        x = np.array([[0, 1, 0], [2, 1, 1], [np.nan, 1, 1], [5, 1, 0]], dtype=float)
        transform = study.prior.Transform.fit(x, np.array([4, 1, 2, 1], dtype=float))
        self.assertEqual(transform.median[0], 0)
        self.assertAlmostEqual(transform.center[0], 7 / 8)
        self.assertEqual(transform.scale[1], 1)
        np.testing.assert_equal(transform.apply(x)[:, -1], x[:, -1])
        x[:, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            study.prior.Transform.fit(x, np.ones(4))

    def test_weight_mass_matches_13d_unequal_counts(self):
        stocks = study.SOURCES
        rows = [r for i, stock in enumerate(stocks) for d in range(2)
                for r in generated(self.split, "train", stock, d, 8 + i + d)]
        totals = {s.removeprefix("SYNTH-"): {} for s in stocks}
        for (stock, date), n in Counter(r.key[:2] for r in rows).items():
            totals[stock.removeprefix("SYNTH-")][date] = n
        expected = study.policy.transfer_weights(totals, 17)
        actual = study.mass(rows, 17)
        self.assertAlmostEqual(actual.sum(), 17)
        for row, weight in zip(rows, actual):
            self.assertAlmostEqual(weight, expected[row.key[0].removeprefix("SYNTH-"), row.key[1]])
        with self.assertRaises(ValueError):
            study.mass(rows[:-12], 17)
        with self.assertRaises(ValueError):
            study.mass(generated(self.split, "holdout", study.TARGET))

    def test_label_blind_size_rotation_matches_per_side(self):
        dates = self.split.roles["train"][:2]
        usable = {(s, day): generated(self.split, "train", s, index, 14)
                  for index, day in enumerate(dates) for s in study.SOURCES}
        matched = study.prior.equal_size(usable, dates)
        self.assertEqual(len(matched), len(set(row.key for row in matched)))
        self.assertEqual(Counter((r.key[1], r.key[-1]) for r in matched),
                         Counter({(day, side): 7 for day in dates for side in ("ask", "bid")}))
        changed = {k: [replace(r, label=1-r.label) for r in reversed(rows)] for k, rows in usable.items()}
        self.assertEqual([r.key for r in matched], [r.key for r in study.prior.equal_size(changed, dates)])
        usable[study.SOURCES[-1], dates[0]] = []
        with self.assertRaisesRegex(ValueError, "quota"):
            study.prior.equal_size(usable, dates)

    def test_target_and_future_fit_rejected_at_model_entry(self):
        clean = generated(self.split, "train", study.SOURCES[0])
        for role, stock in (("holdout", study.TARGET), ("tune", study.SOURCES[0]), ("train", study.SOURCES[1])):
            with self.assertRaises(ValueError):
                study.fit_candidates(self.split, clean + generated(self.split, role, stock), self.primary, (.1,), 8)
        with self.assertRaises(ValueError):
            study.fit_candidates(self.split, [*clean, clean[0]], self.primary, (.1,), 8)

    def test_fit_reproducibility_calibration_and_grid_tie(self):
        train, tune, cal = [generated(self.split, stage, self.primary[0], n=40)
                            for stage in ("train", "tune", "calibrate")]
        def train_grid():
            return study.fit_candidates(self.split, train, self.primary, study.prior.C_VALUES, len(train))
        grid = train_grid()
        self.assertEqual([m.lock_digest() for m in grid], [m.lock_digest() for m in train_grid()])
        self.assertIs(study.select_candidate(grid, [.200000009, .2, .25]), grid[0])
        model, losses = study.tune_arm(self.split, grid, tune, self.primary)
        self.assertEqual(len(losses), 3)
        center_before = model.transform.center.copy()
        coef_before = model.classifier.coef_.copy()
        with self.assertRaises(ValueError):
            study.calibrate_arm(self.split, model, tune, self.primary)
        residual = study.calibrate_arm(self.split, model, cal, self.primary)
        self.assertLess(abs(residual), 1e-11)
        np.testing.assert_array_equal(center_before, model.transform.center)
        np.testing.assert_array_equal(coef_before, model.classifier.coef_)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            study.calibrate_arm(self.split, model, cal, self.primary)

    def test_unknown_sensitivity_preserves_formal_freeze(self):
        gate = study.TransferGate(self.split)
        gate.next_phase = 3
        gate.seal({arm: "1" * 64 for arm in study.ARMS[:2]}, "unsupported quota")
        self.assertEqual(set(gate.model_digests), set(study.ARMS[:2]))
        with self.assertRaises(ValueError):
            gate.seal({arm: "1" * 64 for arm in study.ARMS}, None)

    def test_foreign_or_mutually_missing_key_cannot_disappear(self):
        key = generated(self.split, "holdout", study.TARGET)[0].key
        altered = (study.SOURCES[0], *key[1:])
        probabilities = {arm: {key: .5} for arm in study.ARMS}
        with self.assertRaisesRegex(ValueError, "Foreign"):
            study.paired_target(self.split, probabilities, {key: 1}, {key, altered})
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            study.paired_target(self.split, {**probabilities, "four": {altered: .5}}, {key: 1}, {key})

    def test_registered_interval_missing_slots_and_score_order(self):
        slots = self.split.roles["holdout"]
        keys = [key for day in slots[:54] for key in self.split.grid(study.TARGET, day, "holdout")]
        truth = dict.fromkeys(reversed(keys), 1)
        reference = dict.fromkeys(keys, .5)
        candidate = dict.fromkeys(reversed(keys), .75)
        formal, diagnostic = study.paired_target(self.split, {"pekao": reference, "four": candidate},
                                                 truth, set(keys), unavailable="size sensitivity unavailable")
        self.assertAlmostEqual(formal["equal_date_brier_gain"], .1875)
        self.assertEqual(formal["gains_by_fixed_slot"][-6:], [None] * 6)
        self.assertEqual(diagnostic, {})
        for receipt in formal["interval"]["slot_intervals"].values():
            self.assertEqual((receipt["lower"], receipt["upper"], receipt["confidence"]), (.1875, .1875, .9875))
        self.assertEqual(len(formal["leave_one_date_out"]), 54)

    def test_full_synthetic_transfer_mutation_and_single_join(self):
        first = study.run()
        split = study.Split()
        events = []
        def shift(role):
            events.append(role)
            for row in study.prior.fixture_rows(split, role):
                if role == "holdout":
                    row = replace(row, features=(row.features[0] + 4, *row.features[1:]))
                yield row
        def alternate_labels(rows):
            events.append("label_join")
            return {k: 1-y for k, y in study.prior.target_truth(rows).items()}
        changed = study.run(shift, alternate_labels)
        self.assertEqual(events, ["train", "tune", "calibrate", "holdout", "label_join"])
        for field in ("models", "solver_mass", "tune_losses", "C", "offsets", "train_keys", "calibration_keys", "mask_hash"):
            self.assertEqual(first["fit"][field], changed["fit"][field])
        self.assertNotEqual(first["fit"]["prediction_hash"], changed["fit"]["prediction_hash"])
        self.assertEqual(first["fit"]["fits"], 7)
        self.assertEqual(first["fit"]["fit_rows"]["size_matched"], first["fit"]["fit_rows"]["pekao"])
        self.assertEqual(first["fit"]["C"]["size_matched"], first["fit"]["C"]["four"])
        self.assertEqual(first["fit"]["shared_dates"], [47, 20, 20])
        self.assertEqual(len(first["formal"]["daily"]), 59)
        self.assertIsNone(first["formal"]["gains_by_fixed_slot"][8])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()

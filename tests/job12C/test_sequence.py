from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/12C"))
import compare

np, tcn, pilot = compare.np, compare.tcn, compare.pilot
STEP = 30_000_000_000


class SequenceComparisonTests(unittest.TestCase):
    def test_future_and_padding_perturbations_leave_prior_scores_identical(self):
        rng = np.random.default_rng(3)
        tokens = rng.normal(size=(2, 12, 4))
        valid = np.ones((2, 12), dtype=bool)
        valid[:, :2] = False
        dilations = (1, 2, 4, 4)
        weights = tcn.initialize(4, 5, dilations, 17)
        before, _ = tcn.forward(weights, tokens, valid, dilations)
        tokens[:, :2] += 99
        tokens[:, 8:] -= 99
        after, _ = tcn.forward(weights, tokens, valid, dilations)
        np.testing.assert_array_equal(before[:, :8], after[:, :8])
        self.assertGreater(np.max(np.abs(before[:, 8:]-after[:, 8:])), 0.01)

    def test_receptive_field_reaches_first_token_but_never_slot_before(self):
        dilations = (1, 2, 4, 4)
        weights = tcn.initialize(1, 2, dilations, 17)
        for name, weight in weights.items():
            weight.fill(0 if name.endswith("bias") else 0.2)
        x = np.zeros((1, 13, 1))
        valid = np.ones((1, 13), dtype=bool)
        baseline, _ = tcn.forward(weights, x, valid, dilations)
        x[:, 0, :] = 1
        changed, _ = tcn.forward(weights, x, valid, dilations)
        self.assertGreater(changed[0, 11], baseline[0, 11])
        self.assertEqual(changed[0, 12], baseline[0, 12])

    def test_gradients_match_central_difference(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(2, 5, 2))
        valid = np.array([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=bool)
        dilations = (1, 2)
        weights = tcn.initialize(2, 3, dilations, 41)

        def objective():
            scores, cache = tcn.forward(weights, x, valid, dilations)
            value, error = tcn.loss(scores, np.array([0, 1]))
            return value, tcn.backward(weights, cache, error, dilations)

        _, gradients = objective()
        epsilon = 1e-6
        for name, weight in weights.items():
            for idx in np.ndindex(weight.shape):
                original = weight[idx]
                weight[idx] = original + epsilon
                plus, _ = objective()
                weight[idx] = original - epsilon
                minus, _ = objective()
                weight[idx] = original
                self.assertAlmostEqual((plus-minus)/(2*epsilon), gradients[name][idx], places=7)

    def test_held_labels_and_late_features_do_not_influence_fit_or_earlier_predictions(self):
        keys = [(day, index*STEP, side) for day in ("a", "b", "c")
                for index in range(12) for side in ("ask", "bid")]
        raw = np.random.default_rng(21).normal(size=(len(keys), 4))
        y = np.tile([0, 1], len(keys)//2)
        cfg = dict(window_tokens=5, temporal_conv=dict(width=4, dilations=[1, 1, 2],
                                                       total_updates=8, batch_size=4, learning_rate=.001),
                   linear_history=dict(C=1.0, solver="lbfgs", max_iter=2000))
        train, held = pilot.partition(keys, raw, y, ("a", "b"), ("c",))
        first, receipt = compare.fit(train, cfg, 17, 25)
        perturbed_y = y.copy()
        perturbed_y[-24:] = 1-perturbed_y[-24:]
        raw[-4:] += 1000
        train, transformed = pilot.partition(keys, raw, perturbed_y, ("a", "b"), ("c",))
        repeat, other_receipt = compare.fit(train, cfg, 17, 25)
        self.assertEqual(receipt["selected_keys_sha256"], other_receipt["selected_keys_sha256"])
        for name, weight in first[0].items():
            np.testing.assert_array_equal(weight, repeat[0][name])
        np.testing.assert_array_equal(first[1].coef_, repeat[1].coef_)
        for before, after in zip(first[2], repeat[2], strict=True):
            np.testing.assert_array_equal(before, after)
        for before, after in zip(compare.predict(first, held[1], held[0], cfg),
                                 compare.predict(repeat, transformed[1], transformed[0], cfg), strict=True):
            np.testing.assert_array_equal(before[:-4], after[:-4])

    def test_matched_histories_keep_lags_in_order_and_reset_at_day_boundaries(self):
        keys = [(day, index*STEP, "bid") for day in ("a", "b") for index in range(4)]
        raw = np.arange(8).reshape(-1, 1)
        standard = (np.zeros(1), np.zeros(1), np.ones(1))
        values, valid = compare.windows(raw, keys, standard, 3)
        actual = compare.lagged_features(values, valid)
        np.testing.assert_array_equal(actual[4], [0, 0, 4, 0, 0, 1])
        np.testing.assert_array_equal(actual[7], [5, 6, 7, 1, 1, 1])

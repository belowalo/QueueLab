from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/10C"))
import pilot
import encoder

np = pilot.np
STEP = 30_000_000_000


def keys(days, count):
    return [(day, t*STEP, side) for day in days for t in range(count) for side in ("ask", "bid")]


class PilotTests(unittest.TestCase):
    def test_causal_key_windows_with_left_padding_and_no_session_crossing(self):
        entries = keys(("a", "b"), 4)
        indices = pilot.make_windows(entries, 3)
        np.testing.assert_array_equal(indices[8], [-1, -1, 8])
        np.testing.assert_array_equal(indices[9], [-1, -1, 9])
        np.testing.assert_array_equal(indices[15], [11, 13, 15])
        absent = pilot.make_windows([entries[0], entries[4], entries[6]], 3)
        np.testing.assert_array_equal(absent[1], [-1, -1, 1])
        with self.assertRaises(ValueError):
            pilot.make_windows([entries[0], entries[0]], 3)

    def test_nested_sampling_keeps_both_sides_and_expected_sizes_per_day(self):
        entries = keys(("a", "b", "c"), 600)
        selection = [set(pilot.label_subset(entries, q, 17)) for q in (5, 25, 100)]
        self.assertTrue(selection[0] < selection[1] < selection[2])
        self.assertEqual([len(s) for s in selection], [180, 900, 3600])
        for i in selection[0]:
            self.assertIn(i ^ 1, selection[0])
        self.assertEqual(selection[0], set(pilot.label_subset(entries, 5, 17)))
        self.assertNotEqual(selection[0], set(pilot.label_subset(entries, 5, 41)))

    def test_mask_is_contiguous_real_and_leaves_earlier_context(self):
        tokens = np.ones((9, 8, 4))
        tokens[..., -1] = 0
        valid = np.arange(8)[None, :] >= np.arange(9)[:, None] % 4
        hidden, mask = encoder.hide_block(tokens, valid, 3, np.random.default_rng(22))
        for keep, segment in zip(valid, mask, strict=True):
            positions = np.flatnonzero(segment)
            self.assertEqual(len(positions), 3)
            np.testing.assert_array_equal(np.diff(positions), [1, 1])
            self.assertTrue(keep[segment].all())
            self.assertGreater(positions[0], np.argmax(keep))
        np.testing.assert_array_equal(hidden[..., -1], mask)
        self.assertTrue((hidden[..., :-1][mask] == 0).all())
        np.testing.assert_array_equal(hidden[~mask], tokens[~mask])

    def test_encoder_does_not_see_future_positions(self):
        rng = np.random.default_rng(19)
        tokens = rng.normal(size=(2, 6, 4))
        valid = np.ones((2, 6), dtype=bool)
        weights = encoder.initialize(rng, 4, 5, 3)
        before, _ = encoder.forward(weights, tokens, valid)
        tokens[:, 3:, :] += 50
        after, _ = encoder.forward(weights, tokens, valid)
        np.testing.assert_array_equal(before[:, :3], after[:, :3])
        self.assertGreater(np.max(np.abs(before[:, 3:]-after[:, 3:])), 0.01)

    def test_gradients_match_central_differences_for_both_objectives(self):
        rng = np.random.default_rng(21)
        tokens = rng.normal(size=(2, 5, 3))
        tokens[..., -1] = 0
        valid = np.array([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=bool)
        weights = encoder.initialize(rng, 3, 3, 2)
        hidden, mask = encoder.hide_block(tokens, valid, 2, rng)

        def check(inputs, objective):
            def objective_value():
                output, cache = encoder.forward(weights, inputs, valid)
                loss, error = objective(output)
                return loss, encoder.backward(weights, cache, error)

            _, gradients = objective_value()
            eps = 1e-6
            for key, array in weights.items():
                for idx in np.ndindex(array.shape):
                    saved = array[idx]
                    array[idx] = saved + eps
                    plus, _ = objective_value()
                    array[idx] = saved - eps
                    minus, _ = objective_value()
                    array[idx] = saved
                    self.assertAlmostEqual(gradients[key][idx], (plus-minus)/(2*eps), places=7)

        check(tokens, lambda output: encoder.supervised_loss(output, np.array([0, 1])))
        check(hidden, lambda output: encoder.reconstruction_loss(output, tokens[..., :-1], mask))

    def test_train_fit_and_prior_predictions_resist_future_perturbation(self):
        rng = np.random.default_rng(24)
        entries = keys(("a", "b", "c"), 16)
        raw = rng.normal(size=(len(entries), 4))
        labels = np.tile([0, 1], len(entries)//2)
        cfg = dict(window_tokens=5, batch_size=4, total_updates=6, masked_updates=2,
                   contiguous_mask_tokens=2, hidden_width=4, learning_rate=0.001)
        train, held = pilot.partition(entries, raw, labels, ("a", "b"), ("c",))
        models, scaler, stats = pilot.run_fit(*train, cfg, 17, 25)
        self.assertEqual(stats["stages"]["scratch"]["updates"],
                         stats["stages"]["masked"]["updates"] + stats["stages"]["fine_tune"]["updates"])
        raw[-4:] += 10000
        labels[-4:] = 1-labels[-4:]
        altered_train, altered_held = pilot.partition(entries, raw, labels, ("a", "b"), ("c",))
        repeat, altered_scaler, _ = pilot.run_fit(*altered_train, cfg, 17, 25)
        for first, second in zip(scaler, altered_scaler, strict=True):
            np.testing.assert_array_equal(first, second)
        for name, weights in models.items():
            self.assertTrue(all(np.array_equal(value, repeat[name][k]) for k,value in weights.items()))
            p = pilot.predict(weights, held[1], held[0], scaler, 5)
            q = pilot.predict(weights, altered_held[1], altered_held[0], altered_scaler, 5)
            np.testing.assert_array_equal(p[:-4], q[:-4])
        for invalid in ((("b", "c"), ("a",)), (("a", "b"), ("b", "c"))):
            with self.assertRaises(ValueError):
                pilot.partition(entries, raw, labels, *invalid)

    def test_side_reflection_uses_only_allowlisted_aggregate_columns(self):
        size = len(pilot.COLUMNS)
        raw = np.tile(np.arange(size, dtype=float), (2, 1))
        oriented = pilot.side_reflection(raw, np.array(["ask", "bid"]))
        place = {name:i for i,name in enumerate(pilot.COLUMNS)}
        self.assertFalse(any("count" in c or "age" in c or "largest" in c for c in pilot.COLUMNS))
        self.assertEqual(oriented[0, place["bid_1_price"]], 0)
        self.assertEqual(oriented[1, place["bid_1_price"]], 0)
        self.assertEqual(oriented[0, place["bid_1_size"]], raw[0, place["ask_1_size"]])
        self.assertEqual(oriented[0, place["imbalance_l1"]], -oriented[1, place["imbalance_l1"]])

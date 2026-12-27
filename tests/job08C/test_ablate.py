from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest
from unittest.mock import patch

SPEC = spec_from_file_location(
    "ablate", Path(__file__).resolve().parents[2] / "research/08C/ablate.py",
)
ablate = module_from_spec(SPEC)
SPEC.loader.exec_module(ablate)
np, pd = ablate.np, ablate.pd


class AblationTests(unittest.TestCase):
    def test_extras_partition_and_model_columns(self):
        groups = list(ablate.GROUPS.values())
        self.assertEqual([len(g) for g in groups], [20, 10, 40])
        self.assertEqual(set().union(*map(set, groups)), set(ablate.EXTRAS))
        self.assertEqual(sum(map(len, groups)), len(ablate.EXTRAS))
        self.assertFalse(set(ablate.KEY).intersection(ablate.FULL))

    def test_paired_gain_direction_and_alignment(self):
        y = [0, 1]
        self.assertGreater(ablate.paired_gain(y, [.4, .6], [.2, .8]), 0)
        self.assertLess(ablate.paired_gain(y, [.2, .8], [.4, .6]), 0)
        self.assertAlmostEqual(ablate.paired_gain(y, [.2, .8], [.2, .8]), 0)
        with self.assertRaises(ValueError):
            ablate.paired_gain(y, [.2], [.2, .8])

    def test_permutation_preserves_dates_and_whole_paired_blocks(self):
        days = np.repeat(["a", "b"], 40)
        perm = ablate.block_order(days, 1702, block_rows=4)
        np.testing.assert_array_equal(perm, ablate.block_order(days, 1702, block_rows=4))
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(days)))
        np.testing.assert_array_equal(days, days[perm])
        self.assertFalse(np.array_equal(perm, np.arange(len(days))))
        for block in perm.reshape(-1, 4):
            self.assertEqual(block[0] % 4, 0)
            np.testing.assert_array_equal(block, np.arange(block[0], block[0]+4))
        with self.assertRaises(ValueError):
            ablate.block_order(days[:-1], 1702, block_rows=4)

    def test_fold_uses_common_held_rows_and_prefixes(self):
        days = np.repeat(ablate.DAYS, 80)
        data = pd.DataFrame(dict(day=days, t_ns=np.arange(len(days))//2,
                                 side=np.tile(["ask", "bid"], len(days)//2)))
        x = pd.DataFrame({column: np.arange(len(days), dtype=float) for column in ablate.FULL})
        y = np.arange(len(days)) % 2
        day = ablate.DAYS[4]

        def fake_score(train, train_y, held, truth, columns, **settings):
            self.assertTrue((data.day.iloc[train.index] < day).all())
            self.assertTrue((data.day.iloc[held.index] == day).all())
            np.testing.assert_array_equal(y[train.index], train_y)
            np.testing.assert_array_equal(y[held.index], truth)
            np.testing.assert_array_equal(train[ablate.COUNT[0]], train.index)
            np.testing.assert_array_equal(held[ablate.EXTRAS[0]], held.index)
            return np.full(len(held), .5), {"brier": .25}

        with patch.object(ablate, "score", side_effect=fake_score):
            predictions, fold = ablate.run_fold(data, x, y, day)
        self.assertEqual(len(predictions), 80)
        self.assertEqual(fold["training"], 320)
        self.assertTrue(all(gain == 0 for gain in fold["contrasts"].values()))
        self.assertEqual([v["training"] for v in fold["prefix_sensitivity"].values()],
                         [80, 160, 240, 320])

    def test_logistic_prediction_and_calibration_coverage(self):
        column = ablate.COUNT[0]
        train = pd.DataFrame({column: [0, 0, np.nan, 1, 2, 2]})
        held = pd.DataFrame({column: [np.nan, 2, 100]})
        prediction, metric = ablate.score(train, np.array([0, 0, 0, 1, 1, 1]),
                                           held, np.array([0, 1, 1]), [column])
        self.assertEqual(metric["n"], 3)
        self.assertEqual(sum(band["n"] for band in metric["bands"]), 3)
        self.assertEqual(metric["held_missing_by_column"][column], 1)
        self.assertLess(prediction[0], prediction[1])
        self.assertAlmostEqual(metric["calibration_gap"], prediction.mean() - 2/3)

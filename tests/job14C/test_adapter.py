from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"research/14C"))
from adapter import generated, score, ARMS


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design, cls.labels, cls.arms = generated()

    def test_seed_losses_before_average_and_sign(self):
        for reverse in (False, True):
            arms = []
            for arm in self.arms:
                use_constant = (arm.stream.model == ARMS[0]) != reverse
                p = .5 if use_constant else {17:0.,41:1.,83:.5}[arm.seed]
                arms.append(replace(arm, rows=tuple(replace(row, probability=p) for row in arm.rows)))
            result = score(self.design, self.labels, arms)
            self.assertAlmostEqual(result["mean_gain"], (1 if reverse else -1)/6)

    def test_reordered_and_repeat(self):
        a = score(self.design, self.labels, self.arms)
        b = score(self.design, reversed(self.labels),
                  [replace(arm, rows=arm.rows[::-1]) for arm in reversed(self.arms)])
        self.assertEqual(a,b)
        self.assertEqual(len(a["omit"]),55)
        self.assertEqual([n for n,v in enumerate(a["gain_by_slot"],92) if v is None],[96,100,112,135,147])
        for block, interval in zip((5,10),a["receipt"]["slot_intervals"].values()):
            self.assertEqual((interval["confidence"],interval["block_length"],interval["seed"],interval["draws"]),
                             (.9875,block,91703,20000))

    def test_missing_or_duplicate_seed_and_wrong_subset(self):
        for arms in (self.arms[:-1], self.arms+[self.arms[0]],
                     [replace(self.arms[0],subset_digest="changed"),*self.arms[1:]]):
            with self.assertRaises(ValueError):
                score(self.design,self.labels,arms)

    def test_missing_duplicate_or_unavailable_key(self):
        arm = self.arms[0]
        for rows in (arm.rows[:-1],arm.rows+arm.rows[:1],
                     (replace(arm.rows[0],probability=None,unavailable_reason="bad"),*arm.rows[1:])):
            with self.assertRaises(ValueError):
                score(self.design,self.labels,[replace(arm,rows=rows),*self.arms[1:]])

    def test_missing_outcome_slot_and_below_floor(self):
        with self.assertRaises(ValueError):
            score(self.design,self.labels[24:],self.arms)
        labels = [replace(r,depth_loss=None,unknown_reason="fictional")
                  if r.key.session in self.design.held_days[:2] else r for r in self.labels]
        with self.assertRaisesRegex(ValueError,"floor"):
            score(self.design,labels,self.arms)

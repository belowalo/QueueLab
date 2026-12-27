from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/15C"))
import group as g
from threadpoolctl import threadpool_limits


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with threadpool_limits(limits=1):
            join,cls.streams,cls.arms,cls.members = g.generate()
        cls.design, cls.keys, cls.labels = join.design, join.training_keys, join.load()

    def setUp(self):
        self.reader = Mock(return_value=self.labels)
        self.join = g.SharedJoin(self.design,self.keys,self.reader)

    def test_one_load_and_interval_parity(self):
        r = self.join.run(self.streams,self.arms,self.members)
        self.reader.assert_called_once_with()
        with self.assertRaises(RuntimeError):
            self.join.run(self.streams,self.arms,self.members)
        self.reader.assert_called_once_with()
        self.assertEqual(r["study3"]["delay_0ms"]["equal_date_brier_gain"],0)
        for study in (r["study2"],r["study3"]["delay_100ms"]):
            self.assertEqual(study["interval"],g.interval_receipt(study["slots"],.9875))
            self.assertEqual(len(study["daily"]),55)
        self.assertEqual(r["study4"]["receipt"],g.interval_receipt(r["study4"]["gain_by_slot"],.9875))
        self.assertEqual(r["study1"]["study1_primary"]["interval"]["slot_intervals"]["five_slot"]["confidence"],.95)

    def test_mutated_same_size_membership_denied_before_read(self):
        who = next(iter(self.members))
        altered = self.members[who].copy()
        altered[25] = (*altered[25][:-1],altered[25][0])
        with self.assertRaises(ValueError):
            self.join.run(self.streams,self.arms,self.members | {who:altered})
        self.reader.assert_not_called()

    def test_reject_bad_stream_and_missing_seed_before_load(self):
        for streams, arms in ((self.streams,self.arms[:-2]),
                              (self.streams | {g.COUNT:self.streams[g.COUNT][1:]},self.arms),
                              (self.streams | {g.DELAYS[0]:self.streams[g.DELAYS[1]]},self.arms)):
            with self.assertRaises(ValueError):
                self.join.run(streams,arms,self.members)
        self.reader.assert_not_called()

    def test_failure_consumes_attempt(self):
        self.reader.side_effect = OSError("interrupted")
        with self.assertRaises(OSError):
            self.join.run(self.streams,self.arms,self.members)
        with self.assertRaises(RuntimeError):
            self.join.run(self.streams,self.arms,self.members)
        self.reader.assert_called_once()

    def test_unavailable_comparisons_keep_primary(self):
        arms = self.streams | {"delay_100ms":"synthetic outage"}
        report = self.join.run(arms,"missing seed",{})
        self.assertEqual(report["study4"]["unavailable"],"missing seed")
        self.assertEqual(report["study3"]["delay_100ms"]["unavailable"],"synthetic outage")
        self.assertIn("study1_primary",report["study1"])

    def test_positive_harm_and_gain_and_coverage(self):
        drop = self.design.held_days[0]
        delayed = [replace(row,probability=None,unavailable_reason="early_reset")
                   if row.key.session==drop else replace(row,probability=1.,unavailable_reason=None) for row in self.streams["delay_100ms"]]
        labels = tuple(replace(r,depth_loss=0) if r.depth_loss is not None else r for r in self.labels)
        self.reader.return_value = labels
        clean = [replace(r,probability=.1) if r.probability is not None else r for r in self.streams[g.COUNT]]
        rate = [replace(r,probability=.5) if r.probability is not None else r for r in self.streams[g.RATE]]
        streams = self.streams | {g.COUNT:clean,g.RATE:rate,"delay_100ms":delayed,
                                  "delay_0ms":[replace(r,stream=replace(g.COUNT,scenario="delay_0ms")) for r in clean]}
        r = self.join.run(streams,self.arms,self.members)
        self.assertAlmostEqual(r["study2"]["equal_date_brier_gain"],.24)
        harm = r["study3"]["delay_100ms"]
        self.assertAlmostEqual(harm["equal_date_brier_gain"],.99)
        self.assertIsNone(harm["slots"][0])
        self.assertEqual(len(harm["daily"]),54)
        self.assertEqual(len(r["study2"]["daily"]),55)

    def test_nested_paired_sides_and_actual_membership(self):
        g.validate_members(self.keys,self.members)
        for seed in g.SEEDS:
            groups = self.members[seed,g.ARMS[0]]
            self.assertTrue(set(groups[5]) < set(groups[25]) < set(groups[100]))
            for q in groups:
                self.assertEqual(groups[q],self.members[seed,g.ARMS[1]][q])
                for key in groups[q]:
                    other = key._replace(side="ask" if key.side=="bid" else "bid")
                    if other in self.keys:
                        self.assertIn(other,groups[q])

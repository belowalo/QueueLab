"""Generated-only integration and mutation controls."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch
import integration as j


class Tests(unittest.TestCase):
    def test_prefix_and_label(self):
        book = j.book("SYNTH-BOOK","A")
        revised = j.Replay([replace(e,size=1,total=1) if e.ns==j.T and e.oid==1 else e
                            for e in messages("SYNTH-BOOK","A")],phase_known=True)
        j.np.testing.assert_array_equal(book.inputs(j.T)[0],revised.inputs(j.T)[0])
        self.assertFalse(j.np.array_equal(book.inputs(j.T+1)[0],revised.inputs(j.T+1)[0]))
        self.assertLess(book.before(j.T)["last_event_ns"],j.T)

    def test_target_no_label_access(self):
        split = j.split_api.Split()
        stock = j.split_api.TARGET
        day = split.roles["holdout"][0]
        replay = j.book(stock,day)
        with patch.object(j.audit,"ledger",side_effect=AssertionError("early target label")):
            pair = list(j.daily(split,stock,day,"holdout",replay))
        self.assertEqual(len(pair),1200)
        self.assertTrue(all(r.label is None and r.last_event_ns<r.key[2] for r in pair))
        self.assertEqual(len(set(r.key for r in pair)),1200)
        self.assertEqual(j.matrix(pair).shape,(1200,44))
        with self.assertRaises(ValueError):
            j.matrix([replace(pair[0],features=pair[0].features[:6])])

    def test_key_rejection(self):
        with self.assertRaisesRegex(ValueError,"Foreign target key"):
            j.transfer.paired_target(j.split_api.Split(),dict.fromkeys(j.split_api.ARMS,{}),
                                     {("foreign",):1},set())

    def test_mutate_target(self):
        base = json.loads((j.ROOT/"private/runs/16B/receipt.json").read_text(encoding="utf-8-sig"))
        with j.transfer.threadpool_limits(limits=1):
            altered = j.run(perturb=True,flip=True)
        for name in ("models","train_keys","tune_keys","calibration_keys","solver_mass",
                     "C","offsets","tune_losses","matched_reference_quota_hash","mask_hash"):
            self.assertEqual(base["fit"][name],altered["fit"][name])
        for name in ("feature_hash","prediction_hash"):
            self.assertNotEqual(base["fit"][name],altered["fit"][name])
        self.assertNotEqual(base["formal"]["equal_date_brier_gain"],altered["formal"]["equal_date_brier_gain"])
        sizes = base["fit"]["fit_rows"]
        self.assertEqual(sizes["pekao"],sizes["size_matched"])
        self.assertEqual(sizes["four"],4*sizes["pekao"])
        self.assertEqual(len(set(round(x,6) for x in base["fit"]["solver_mass"].values())),1)
        self.assertEqual(len(base["formal"]["daily"]),59)


def messages(stock,day):
    captured = []
    def capture(events,**kwargs):
        captured.extend(events)
    with patch.object(j,"Replay",capture):
        j.book(stock,day)
    return captured

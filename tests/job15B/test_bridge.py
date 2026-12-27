import unittest
from dataclasses import replace
from math import log1p
import numpy as np
from bridge import Replay, generated, Message, T, STEP, FIELDS, audit, DAY, transfer, feature_values


def altered(extra=(), remove=None):
    events = [ev for ev in generated() if remove is None or not remove(ev)]
    return Replay(sorted([*events, *extra], key=lambda event:event.ns))


class BridgeChecks(unittest.TestCase):
    def setUp(self):
        self.book = Replay(generated())

    def test_full_schema_independent_oracle(self):
        self.assertEqual(len(FIELDS),43)
        prices = dict(bid=10000,ask=10002)
        for i, vector in enumerate(self.book.inputs(T)[0]):
            own = "ask" if i else "bid"
            anchor = prices[own]
            expected = {"spread":20000/anchor, "is_ask":i}
            for n in (1,5):
                bid = sum([8,11,12,13,14][:n])
                ask = sum([24,21,22,23,24][:n])
                expected[f"imbalance_l{n}"] = (1-2*i)*(bid-ask)/(bid+ask)
            for reflected, side in [("bid",own),("ask","bid" if i else "ask")]:
                for k in range(5):
                    price = prices[side] + (-1 if side=="bid" else 1)*k
                    qty = ([8,11,12,13,14] if side=="bid" else [24,21,22,23,24])[k]
                    prefix = f"{reflected}_{k+1}_"
                    expected[prefix+"price"] = (1-2*i)*10000*(price-anchor)/anchor
                    expected[prefix+"size"] = log1p(qty)
                    expected[prefix+"count"] = log1p(2 if side=="ask" and k==0 else 1)
                    expected[prefix+"net_flow"] = -log1p(2) if side=="bid" and k==0 else 0
            self.assertEqual(set(expected),set(transfer.COUNT_FIELDS))
            np.testing.assert_allclose(vector,[expected[name] for name in (*FIELDS,"is_ask")],
                                       atol=1e-14,rtol=0)

    def test_strict_ties_and_clean_endpoint(self):
        self.assertEqual(self.book.before(T)["bids"][10000][0][0],8)
        self.assertEqual(len(self.book.before(T)["asks"][10002]),2)
        self.assertEqual(len(self.book.before(T+1)["asks"][10002]),1)
        self.assertEqual(self.book.before(T+STEP)["bids"][10000][0][0],4)
        self.assertNotIn(10000,self.book.before(T+STEP+1)["bids"])
        rows = iter(self.book.join())
        self.assertEqual(next(rows)[2]["loss"],1)
        self.assertEqual(next(rows)[2]["loss"],0)

    def test_delayed_cutoff_both_ends(self):
        lag = 100_000_000
        for cutoff in (T-lag-STEP,T-lag):
            extra = Message(cutoff,b"M",1,1,10000,9,9,1)
            baseline = self.book.inputs(T-lag)[0]
            # A change at the flow boundary also affects the current book unless restored.
            restore = [Message(T-STEP,b"M",1,1,10000,10,10,1)] if cutoff < T-lag else []
            np.testing.assert_array_equal(altered([extra,*restore]).inputs(T-lag)[0],baseline)
            self.assertFalse(np.array_equal(altered([replace(extra,ns=cutoff-1),*restore]).inputs(T-lag)[0],baseline))

    def test_suffix_changes_loss_only(self):
        changed = altered([Message(T+2,b"M",1,1,10000,9,9,1)])
        np.testing.assert_array_equal(self.book.inputs(T)[0],changed.inputs(T)[0])
        self.assertEqual(next(changed.join())[2]["loss"],0)
        self.assertEqual(next(self.book.join())[2]["loss"],1)

    def test_reset_with_immediate_recovery(self):
        for instant, excluded in ((T-STEP,True),(T,True),(T+STEP,False)):
            stream = [event for event in generated() if event.ns<instant]
            stream.extend(replace(event,ns=instant) for event in generated() if event.ns==T-3*STEP)
            stream.extend(event for event in generated() if event.ns>instant and event.oid==5)
            first = next(Replay(stream).join())[2]
            self.assertEqual("epoch_break" in first["clean_reasons"],excluded)
            self.assertEqual(first["loss"] is None,excluded)

    def test_silence_and_phase(self):
        stale = altered(remove=lambda e: T+STEP < e.ns < T+8*STEP)
        row = list(stale.join())[2]
        self.assertIn("silence",row[2]["clean_reasons"])
        self.assertIsNone(row[2]["loss"])
        strict = next(self.book.join(strict=True))
        self.assertIn("unknown_phase",strict[2]["clean_reasons"])
        self.assertIsNone(strict[1])

    def test_shifted_only_exclusion_clean_truth_stable(self):
        lag = 100_000_000
        book = Replay(generated(),off_phase=((T-STEP-lag,T-STEP),))
        clean, shifted = list(book.join()),list(book.join(lag))
        self.assertEqual([(k,r["loss"],r["better"],r["clean_reasons"]) for k,_,r in clean],
                         [(k,r["loss"],r["better"],r["clean_reasons"]) for k,_,r in shifted])
        self.assertIsNone(shifted[0][1])
        self.assertEqual(shifted[0][2]["input_reasons"],["off_phase"])
        self.assertIsNotNone(clean[0][1])
        self.assertEqual(len(set(k for k,_,_ in clean)),1200)

    def test_invalid_report_and_no_spread(self):
        bad = altered([Message(T-1,b"M",1,1,10000,8,23,1)])
        self.assertIn("start_invalid",next(bad.join())[2]["clean_reasons"])
        single = altered(remove=lambda e:e.side in (2,5))
        key, vector, row = next(single.join())
        self.assertEqual(key[-1],"bid")
        self.assertEqual(row["loss"],1)
        self.assertIsNone(vector)
        self.assertIn("no_two_sided_spread",row["input_reasons"])

    def test_sparse_ladder(self):
        sparse = altered(remove=lambda e:e.oid==12)
        values = sparse.inputs(T)[0]
        self.assertTrue(np.isnan(values[0,FIELDS.index("ask_5_price")]))
        self.assertTrue(np.isnan(values[0,FIELDS.index("ask_5_net_flow")]))
        self.assertEqual(values[0,FIELDS.index("ask_5_count")],0)

    def test_flow_by_original_level_after_reprice(self):
        moved = altered([Message(T-2,b"A",27,1,10001,6,6,1)])
        features = feature_values(moved.before(T),moved.before(T-STEP))
        self.assertEqual(features["bid_1_net_flow"],6)
        self.assertEqual(features["bid_2_net_flow"],-2)
        self.assertEqual(features["bid_2_price"],10000)

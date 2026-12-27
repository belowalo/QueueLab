from datetime import timedelta
from math import expm1
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "06D"))
from replay import Replay

DAY = "2024-01-01"


def seeded():
    replay = Replay(DAY)
    replay.process({"type": "full_snapshot", "sequence": 100,
                    "bids": [["100", "1", "old-bid"]],
                    "asks": [["101", "2", "old-ask"]]})
    send(replay, 0, "received")
    return replay


def send(replay, milliseconds, kind, **fields):
    clock = replay.midnight + timedelta(milliseconds=milliseconds)
    replay.process(dict(type=kind, sequence=replay.sequence + 1,
                        time=clock.isoformat(), **fields))


def opened(replay, milliseconds, oid, quantity="0.5", price="100"):
    send(replay, milliseconds, "open", order_id=oid, side="buy", price=price,
         remaining_size=quantity)


def match(replay, milliseconds, oid):
    send(replay, milliseconds, "match", maker_order_id=oid, taker_order_id="taker",
         side="buy", price="100", size="0.25")


def cancel(replay, milliseconds, oid, remaining):
    send(replay, milliseconds, "done", order_id=oid, side="buy", price="100",
         reason="canceled", remaining_size=remaining)


class ReplayTest(unittest.TestCase):
    def test_sequence_prefix_stale_cutoff_and_unknown_age(self):
        replay = seeded()
        opened(replay, 1000, "first")
        opened(replay, 1100, "second")
        opened(replay, 1101, "third")
        first, second, third = replay.opens.values()
        self.assertAlmostEqual(expm1(first.common[1]), 1000)
        self.assertAlmostEqual(expm1(second.common[1]), 1500)
        self.assertAlmostEqual(expm1(second.stale[1]), 1000)
        self.assertAlmostEqual(expm1(third.stale[1]), 1500)
        self.assertEqual(first.order[-2:], (1, 1))
        self.assertEqual(second.order[2], .5)
        self.assertEqual(second.order[-2:], (1, 0))
        self.assertAlmostEqual(expm1(second.order[3]), .1)

    def test_same_time_future_events_do_not_rewrite_features(self):
        clean, perturbed = seeded(), seeded()
        for replay in (clean, perturbed):
            opened(replay, 1500, "first")
            opened(replay, 1500, "second")
        match(clean, 1500, "first")
        cancel(clean, 1500, "first", "0.25")
        cancel(perturbed, 1500, "first", "0.5")
        for replay in (clean, perturbed):
            send(replay, 6500, "received")
        self.assertEqual(clean.opens, perturbed.opens)
        self.assertEqual([label for _, label in clean.cohort()], [1, 0])
        self.assertEqual([label for _, label in perturbed.cohort()], [0, 0])
        self.assertEqual(clean.counts["cancel_after_match"], 1)
        self.assertEqual(perturbed.counts["cancel_first"], 1)

    def test_accounting_exclusions_and_horizon_boundary(self):
        replay = seeded()
        opened(replay, 999, "warmup")
        opened(replay, 1000, "bad")
        opened(replay, 1100, "edge")
        cancel(replay, 2000, "bad", "0.01")
        opened(replay, 5000, "right_censored")
        match(replay, 6100, "edge")
        send(replay, 6200, "received")
        self.assertEqual([label for _, label in replay.cohort()], [1])
        self.assertEqual(replay.counts["excluded_unresolved"], 1)
        self.assertEqual(replay.counts["excluded_warmup"], 1)
        self.assertEqual(replay.counts["excluded_followup"], 1)
        self.assertAlmostEqual(expm1(replay.opens["edge"].common[1]), 2000)

    def test_reprice_updates_book_and_preserves_observed_age(self):
        replay = seeded()
        opened(replay, 1000, "changed")
        send(replay, 1050, "change", order_id="changed", old_price="100",
             new_price="100.5", old_size="0.5", new_size="0.3")
        opened(replay, 1100, "next", price="100.5")
        next_row = replay.opens["next"]
        self.assertAlmostEqual(expm1(next_row.common[1]), 300)
        self.assertAlmostEqual(expm1(next_row.order[3]), .1)
        self.assertEqual(replay.counts["active_price_changes"], 1)

    def test_gap_and_missing_maker_fail_closed(self):
        replay = seeded()
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            replay.process({"type": "received", "sequence": 103})
        with self.assertRaisesRegex(ValueError, "maker reference"):
            match(replay, 1200, "missing")

    def test_observed_resting_taker_is_debited_and_excluded(self):
        replay = seeded()
        opened(replay, 1200, "first")
        send(replay, 1300, "match", maker_order_id="old-ask", taker_order_id="first",
             side="sell", price="101", size="0.25")
        opened(replay, 1400, "next")
        send(replay, 6500, "received")
        self.assertAlmostEqual(expm1(replay.opens["next"].common[1]), 1250)
        self.assertEqual(len(list(replay.cohort())), 1)
        self.assertEqual(replay.counts["excluded_unresolved"], 1)

    def test_flow_uses_prior_sequence_only(self):
        replay = seeded()
        opened(replay, 1100, "prior")
        match(replay, 1100, "prior")
        opened(replay, 1100, "later")
        opened(replay, 2101, "expired")
        self.assertEqual(replay.opens["prior"].common[-4:], (0, 0, 0, 0))
        self.assertAlmostEqual(expm1(replay.opens["later"].common[-2]), 250)
        self.assertEqual(replay.opens["expired"].common[-4:], (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()


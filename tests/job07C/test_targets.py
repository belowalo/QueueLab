"""Synthetic checks for the 07C snapshot consumer and leakage boundary."""

from datetime import datetime, timezone
import unittest

from queuelab.warsaw_targets import (
    DAYS, FEATURE_FIELDS, KEY, LABEL_FIELDS, SECOND_NS, STEP_NS, VIEWS,
    feature_values, grid, label_values, panel_rows,
)

T = grid(DAYS[0]).start


def book(t=T, *, bids=None, asks=None, valid=True, reason=None, epoch=1, last=None):
    return dict(
        t_ns=t, valid=valid, reason=reason, epoch=epoch,
        bids={} if bids is None else bids, asks={} if asks is None else asks,
        last_event_ns=t-1 if last is None else last,
    )


def level(size, opened=None):
    return ((size, opened),)


def adapter(order_events, trades=()):
    """Reference strict selector with a separate, irrelevant trade tape."""
    def snapshots(day, times):
        # A trade is deliberately incapable of advancing the order prefix.
        events = iter(sorted(
            [(timestamp, state) for timestamp, state in order_events]
            + [(timestamp, None) for timestamp in trades],
            key=lambda event: event[0],
        ))
        state = dict(valid=False, reason="uninitialized", epoch=0, last=T-120*SECOND_NS)
        event = next(events, None)
        for t in times:
            while event is not None and event[0] < t:
                timestamp, update = event
                if update is not None:
                    state = dict(last=timestamp, **update)
                event = next(events, None)
            yield book(t, **state)
    return snapshots


class WarsawTargetsTests(unittest.TestCase):
    def test_grid_is_exact_and_whitelisted(self):
        for day in DAYS:
            times = grid(day)
            self.assertEqual(len(times), 601)
            self.assertEqual(times.step, STEP_NS)
            for t, hour in ((times[0], 9), (times[-1], 14)):
                dt = datetime.fromtimestamp(t // SECOND_NS, tz=timezone.utc)
                self.assertEqual(dt.strftime("%Y%m%d %H:%M"), f"{day} {hour:02d}:00")
        with self.assertRaises(ValueError):
            grid("20170111")

    def test_integer_threshold_even_and_odd(self):
        for q, remaining, expected in ((10, 5, 1), (10, 6, 0), (9, 4, 1), (9, 5, 0)):
            for side in ("bid", "ask"):
                with self.subTest(q=q, remaining=remaining, side=side):
                    start = book(**{side + "s": {100: level(q)}})
                    end = book(T+STEP_NS, **{side + "s": {100: level(remaining)}})
                    self.assertEqual(label_values(start, end, side)["depth_loss"], expected)

    def test_observed_disappearance_and_missing_data(self):
        start = book(bids={100: level(10)})
        empty = label_values(start, book(T+STEP_NS), "bid")
        self.assertEqual((empty["depth_loss"], empty["end_size_at_start_price"]), (1, 0))
        end = book(T+STEP_NS, valid=False, reason="missing_feed")
        missing = label_values(start, end, "bid")
        self.assertIsNone(missing["depth_loss"])
        self.assertIsNone(missing["end_size_at_start_price"])
        self.assertIsNone(missing["better_quote_at_end"])
        self.assertEqual(missing["unknown_reason"], "invalid_end:missing_feed")

    def test_invalid_start_empty_side_and_reset(self):
        end = book(T+STEP_NS, bids={100: level(10)}, epoch=2)
        for start, reason in (
            (book(valid=False, reason="bad_sum"), "invalid_start:bad_sum"),
            (book(asks={101: level(8)}), "empty_start_side"),
            (book(bids={100: level(10)}), "epoch_change"),
        ):
            with self.subTest(reason=reason):
                label = label_values(start, end, "bid")
                self.assertIsNone(label["depth_loss"])
                self.assertEqual(label["unknown_reason"], reason)
        self.assertTrue(all(value is None for value in feature_values(book(valid=False)).values()))

    def test_repricing_and_side_symmetry(self):
        for side, better, worse in (("bid", 101, 99), ("ask", 99, 101)):
            start = book(**{side + "s": {100: level(10), worse: level(100)}})
            for p, old_size, loss, improvement in (
                (better, 0, 1, 1), (worse, 0, 1, 0), (better, 8, 0, 1),
            ):
                end_levels = {p: level(25)}
                if old_size:
                    end_levels[100] = level(old_size)
                end = book(T+STEP_NS, **{side + "s": end_levels})
                label = label_values(start, end, side)
                self.assertEqual(
                    (label["start_price"], label["end_size_at_start_price"],
                     label["depth_loss"], label["better_quote_at_end"]),
                    (100, old_size, loss, improvement),
                )

    def test_views_and_order_statistics(self):
        bids = {100: ((6, None), (2, T-5*SECOND_NS), (2, T-7*SECOND_NS))}
        bids.update({price: level(3) for price in range(95, 100)})
        previous = book(T-STEP_NS, bids={99: level(4), 100: level(14)})
        start = book(bids=bids, asks={102: level(5)})
        x = feature_values(start, previous)
        self.assertEqual(set(x), set(FEATURE_FIELDS) - set(KEY))
        self.assertEqual(x["spread"], 2)
        self.assertAlmostEqual(x["imbalance_l1"], 1/3)
        self.assertAlmostEqual(x["imbalance_l5"], 17/27)
        self.assertEqual(x["bid_5_price"], 96)
        self.assertEqual(x["ask_2_size"], 0)
        self.assertIsNone(x["ask_2_price"])
        self.assertEqual(x["bid_1_count"], 3)
        self.assertEqual(x["bid_1_largest_share"], 0.6)
        self.assertEqual(x["bid_1_concentration"], 0.44)
        self.assertEqual(x["bid_1_age_unknown_count"], 1)
        self.assertEqual(x["bid_1_age_min_s"], 5)
        self.assertEqual(x["bid_1_age_median_s"], 6)
        self.assertEqual(x["bid_1_age_max_s"], 7)
        self.assertEqual(x["bid_1_age_mean_s"], 6)
        self.assertIsNone(x["ask_1_age_mean_s"])
        self.assertEqual(x["bid_1_net_flow"], -4)
        self.assertEqual(x["bid_2_net_flow"], -1)
        self.assertEqual(x["ask_1_net_flow"], 5)
        self.assertIsNone(x["ask_2_net_flow"])
        self.assertEqual(VIEWS["constant"], ())
        self.assertLess(set(VIEWS["aggregate"]), set(VIEWS["aggregate_with_count"]))
        self.assertLess(set(VIEWS["aggregate_with_count"]), set(VIEWS["order_aware"]))
        self.assertEqual(set(FEATURE_FIELDS) & set(LABEL_FIELDS), set(KEY))

    def test_flow_missing_across_invalid_previous_or_epoch_change(self):
        start = book(bids={100: level(10)})
        for previous in (
            None, book(T-STEP_NS, valid=False), book(T-STEP_NS, epoch=0),
        ):
            self.assertIsNone(feature_values(start, previous)["bid_1_net_flow"])

    def test_tied_start_and_end_messages(self):
        states = [
            (T-STEP_NS-1, dict(bids={100: level(10)})),
            (T, dict(bids={100: level(1)})),
            (T, dict(bids={100: level(6)})),
            (T+STEP_NS, dict(bids={})),
        ]
        rows = iter(panel_rows(DAYS[0], adapter(states)))
        feature, label = next(rows)
        self.assertEqual(feature["bid_1_size"], 10)
        self.assertEqual(label["end_size_at_start_price"], 6)
        self.assertEqual(label["depth_loss"], 0)
        next(rows)
        feature, label = next(rows)
        self.assertEqual(feature["bid_1_size"], 6)
        self.assertEqual(label["depth_loss"], 1)

    def test_future_mutation_isolated_to_correct_rows(self):
        prior = [(T-STEP_NS-1, dict(bids={100: level(10)}, asks={101: level(4)}))]
        early = (T+1, dict(bids={100: level(3)}, asks={101: level(2)}))
        late = (T+STEP_NS+1, dict(bids={99: level(1)}))
        original = list(panel_rows(DAYS[0], adapter(prior)))
        changed = list(panel_rows(DAYS[0], adapter(prior+[early])))
        later = list(panel_rows(DAYS[0], adapter(prior+[early, late])))
        self.assertEqual([row[0] for row in original[:2]], [row[0] for row in changed[:2]])
        self.assertNotEqual([row[1] for row in original[:2]], [row[1] for row in changed[:2]])
        self.assertEqual(changed[:2], later[:2])
        self.assertNotEqual(changed[2][1], later[2][1])
        self.assertEqual(changed[2][0], later[2][0])

    def test_stale_trades_and_genuine_order_silence(self):
        prior = [(T-100*SECOND_NS, dict(bids={100: level(10)}))]
        tape = [T-60*SECOND_NS, T+1, T+STEP_NS]
        first = next(panel_rows(DAYS[0], adapter(prior)))
        self.assertEqual(first, next(panel_rows(DAYS[0], adapter(prior, tape))))
        self.assertEqual(first[1]["depth_loss"], 0)
        missing = (T+5, dict(valid=False, reason="missing_feed"))
        _, label = next(panel_rows(DAYS[0], adapter(prior+[missing], tape)))
        self.assertIsNone(label["depth_loss"])
        self.assertEqual(label["unknown_reason"], "invalid_end:missing_feed")

    def test_all_keys_match_even_for_unknowns(self):
        rows = list(panel_rows(DAYS[0], adapter([])))
        self.assertEqual(len(rows), 1200)
        keys = []
        for feature, label in rows:
            key = tuple(feature[k] for k in KEY)
            self.assertEqual(key, tuple(label[k] for k in KEY))
            self.assertIsNone(label["depth_loss"])
            keys.append(key)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(keys[-1], (DAYS[0], grid(DAYS[0])[-2], "ask"))

    def test_prefix_validation_and_wrong_cutoff(self):
        with self.assertRaises(ValueError):
            feature_values(book(last=T))
        with self.assertRaises(ValueError):
            feature_values(book(bids={100: level(5, T)}))
        with self.assertRaises(ValueError):
            label_values(book(), book(T+STEP_NS, last=T+STEP_NS), "ask")
        with self.assertRaises(ValueError):
            label_values(book(), book(T+STEP_NS-1), "ask")
        with self.assertRaises(ValueError):
            feature_values(book(), book(T-1))
        with self.assertRaises(ValueError):
            next(panel_rows(DAYS[0], lambda day, times: iter([book()])))


if __name__ == "__main__":
    unittest.main()

from datetime import date
from itertools import islice
import json
import random
import unittest

from queuelab.book import BookState, decisions, iter_books


DAY = "2024-01-01"
START = (date.fromisoformat(DAY) - date(1970, 1, 1)).days * 86_400_000_000
SECOND = 1_000_000
SYMBOL = "BTCUSDT"


def row(number, offset, side, price, qty, snapshot=False):
    return dict(symbol=SYMBOL, day=DAY, row=number, local_us=START + offset,
                exchange_us=START - number, side=side, px=price, qty=qty,
                snapshot=snapshot)


def sorted_reference(batches):
    """Slow oracle that sorts both full maps on every batch."""
    bid, ask = {}, {}
    epoch = 0
    for batch in batches:
        if batch[0]["snapshot"]:
            bid, ask = {}, {}
            epoch += 1
        for event in batch:
            levels = bid if event["side"] == "bid" else ask
            if event["qty"] == 0:
                levels.pop(event["px"], None)
            else:
                levels[event["px"]] = event["qty"]
        yield epoch, tuple(sorted(bid.items(), reverse=True)[:10]), tuple(sorted(ask.items())[:10])


def random_batches(seed):
    rng = random.Random(seed)
    ordinal = 0
    for batch in range(1, 301):
        snapshot = batch in {1, 77, 155, 222}
        edits = [("bid", 100, 10), ("ask", 200, 10)] if snapshot else []
        for _ in range(rng.randint(1, 14)):
            side = rng.choice(("bid", "ask"))
            price = rng.randrange(51, 100) if side == "bid" else rng.randrange(201, 250)
            edits.append((side, price, rng.choice((0, 0, 10, 20, 30))))
        result = []
        for side, price, qty in edits:
            ordinal += 1
            result.append(row(ordinal, batch * 10_000, side, price, qty, snapshot))
        yield result


def decision_rows():
    # A batch exactly at 30 s is unavailable to the 30 s decision.
    yield row(1, 0, "bid", 100, 10_000_001, True)
    yield row(2, 0, "ask", 102, 10_000_001, True)
    for second in range(2, 29, 2):
        yield row(second // 2 + 2, second * SECOND, "bid", 100, 10_000_001)
    # Exact 1% on the ask excludes both sides at 40 s.
    yield row(17, 30 * SECOND, "ask", 102, 10_000_000)
    for second in range(32, 39, 2):
        yield row(second // 2 + 2, second * SECOND, "bid", 100, 10_000_001)


class BookTests(unittest.TestCase):
    def test_sorted_oracle_across_4800_random_batches(self):
        for seed in range(16):
            batches = list(random_batches(seed))
            expected = sorted_reference(batches)
            books = iter_books(event for batch in batches for event in batch)
            for ordinal, (source, book, (epoch, bids, asks)) in enumerate(
                zip(batches, books, expected, strict=True), start=1
            ):
                self.assertEqual((book["epoch"], book["bids"], book["asks"]), (epoch, bids, asks))
                self.assertEqual(book["batch"], ordinal)
                self.assertTrue(book["valid"])
                self.assertEqual(book["row_first"], source[0]["row"])
                self.assertEqual(book["row_last"], source[-1]["row"])
                self.assertEqual(book["exchange_min_us"], source[-1]["exchange_us"])
                self.assertEqual(book["exchange_max_us"], source[0]["exchange_us"])
                self.assertEqual(book["changes"], tuple((r["side"], r["px"], r["qty"]) for r in source))

    def test_atomic_updates_off_touch_and_unknown_deletes(self):
        rows = [row(i, 0, "bid", 100 - i, i, True) for i in range(1, 13)]
        rows += [row(13, 0, "ask", 101, 10, True),
                 row(14, 1, "bid", 102, 5), row(15, 1, "bid", 102, 0),
                 row(16, 1, "bid", 89, 77), row(17, 1, "ask", 200, 0)]
        rows += [row(i + 18, 2, "bid", 99 - i, 0) for i in range(10)]
        state = BookState()
        first, second, third = iter_books(iter(rows), state=state)
        self.assertTrue(second["valid"])
        self.assertEqual(first["bids"], second["bids"])
        self.assertIsInstance(first["bids"], tuple)
        self.assertIsInstance(first["bids"][0], tuple)
        self.assertIn(("bid", 89, 77), second["changes"])
        self.assertIn(("ask", 200, 0), second["changes"])
        self.assertEqual(state.unknown_deletes, 1)
        self.assertEqual(third["bids"], ((89, 77), (88, 12)))
        self.assertEqual(first["bids"][0], (99, 1))

    def test_corruption_requires_snapshot_and_reconnect_clears_depth(self):
        rows = [
            row(1, 0, "bid", 99, 10),
            row(2, 1, "bid", 100, 8, True), row(3, 1, "ask", 110, 8, True),
            row(4, 2, "bid", 110, 5), row(5, 3, "bid", 110, 0),
            row(6, 4, "bid", 101, 8, True), row(7, 4, "ask", 109, 8, True),
            row(8, 5, "ask", 109, 0), row(9, 6, "ask", 109, 8),
            row(10, 7, "bid", 102, 8, True), row(11, 8, "ask", 108, 8, True),
            row(12, 9, "bid", 102, -1), row(13, 10, "bid", 102, 10),
        ]
        books = list(iter_books(rows))
        self.assertEqual([b["reason"] for b in books], [
            "awaiting_snapshot", "", "crossed_touch", "awaiting_snapshot", "",
            "empty_side", "awaiting_snapshot", "empty_side", "", "corrupt_change",
            "awaiting_snapshot",
        ])
        self.assertEqual([b["epoch"] for b in books], [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        self.assertEqual(books[4]["bids"], ((101, 8),))

    def test_reset_within_a_tied_batch_keeps_only_the_new_epoch_edits(self):
        rows = [
            row(1, 0, "bid", 100, 8, True), row(2, 0, "ask", 110, 8, True),
            row(3, 1, "bid", 105, 8), row(4, 1, "bid", 103, 8, True),
            row(5, 1, "ask", 109, 8, True), row(6, 1, "ask", 108, 8),
            row(7, 1, "bid", 101, 8, True), row(8, 1, "ask", 107, 8, True),
        ]
        _, reset = iter_books(rows)
        self.assertEqual((reset["epoch"], reset["batch"]), (3, 2))
        self.assertEqual((reset["row_first"], reset["row_last"]), (3, 8))
        self.assertEqual(reset["changes"], (("bid", 101, 8), ("ask", 107, 8)))
        self.assertEqual(reset["bids"], ((101, 8),))
        self.assertTrue(reset["valid"])

    def test_delta_cannot_rescue_incomplete_snapshot(self):
        rows = [row(1, 0, "bid", 102, 8, True), row(2, 1, "ask", 108, 8),
                row(3, 2, "ask", 109, 8, True), row(4, 3, "bid", 101, 8, True)]
        books = list(iter_books(rows))
        self.assertEqual([b["reason"] for b in books],
                         ["empty_side", "awaiting_snapshot", "empty_side", ""])
        self.assertEqual(books[-1]["epoch"], 2)

    def test_rejects_unusable_clock_or_row_order(self):
        first = row(1, 2, "bid", 100, 8, True)
        for invalid in (row(2, 1, "ask", 110, 8), row(1, 3, "ask", 110, 8),
                        row(2, -1, "ask", 110, 8),
                        dict(row(2, 3, "ask", 110, 8), exchange_us=True)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    list(iter_books((first, invalid)))

    def test_checkpoint_suffix_parity_and_tamper(self):
        batches = list(random_batches(91))
        rows = [event for batch in batches for event in batch]
        state = BookState()
        first = list(islice(iter_books(iter(rows), state=state), 154))
        checkpoint = json.loads(json.dumps(state.checkpoint()))
        restored = BookState.restore(checkpoint)
        self.assertEqual(restored.checkpoint(), checkpoint)
        suffix = rows[state.row_last:]
        self.assertEqual(first + list(iter_books(suffix, state=restored)), list(iter_books(rows)))
        self.assertEqual(restored.checkpoint(), BookState.restore(restored.checkpoint()).checkpoint())
        with self.assertRaises(ValueError):
            list(iter_books(rows[state.row_last - 1:], state=state))
        checkpoint["payload"]["depth"]["bid"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            BookState.restore(checkpoint)

    def test_decision_exact_warmup_stale_and_size_boundaries(self):
        output = list(islice(decisions(iter_books(decision_rows()), SYMBOL, DAY), 12))
        self.assertEqual([d["side"] for d in output], ["buy", "sell"] * 6)
        self.assertEqual([d["reason"] for d in output[::2]],
                         ["no_book", "warmup", "warmup", "", "child_too_large", "stale_depth"])
        self.assertEqual(output[6]["input_end_us"], START + 28 * SECOND)
        self.assertEqual(output[6]["age_us"], 2 * SECOND)
        self.assertEqual(output[6]["mid2"], 202)
        self.assertEqual(output[6]["size"], 100_000)
        self.assertEqual(output[6]["t_us"], START + 30 * SECOND)

    def test_future_and_equal_time_changes_leave_prefix_identical(self):
        rows = list(decision_rows())
        changed = [dict(r, qty=0) if r["local_us"] >= START + 30 * SECOND else r for r in rows]
        baseline = list(islice(decisions(iter_books(rows), SYMBOL, DAY), 10))
        perturbed = list(islice(decisions(iter_books(changed), SYMBOL, DAY), 10))
        self.assertEqual(json.dumps(baseline[:8]).encode(), json.dumps(perturbed[:8]).encode())
        self.assertNotEqual(baseline[8:], perturbed[8:])

    def test_stale_gap_and_reset_restart_warmup(self):
        rows = list(decision_rows())[:16]
        rows.extend([row(17, 38 * SECOND, "bid", 100, 10_000_002),
                     row(18, 48 * SECOND, "bid", 100, 10_000_002, True),
                     row(19, 48 * SECOND, "ask", 102, 10_000_002, True)])
        output = list(islice(decisions(iter_books(rows), SYMBOL, DAY), 12))
        self.assertEqual([d["reason"] for d in output[6::2]], ["", "warmup", "warmup"])
        self.assertEqual([d["epoch"] for d in output[6::2]], [1, 1, 2])

    def test_full_day_empty_grid_and_eth(self):
        result = list(decisions(iter(()), "ETHUSDT", DAY, spacing_s=20))
        self.assertEqual(len(result), 8_640)
        self.assertEqual(result[0]["t_us"], START)
        self.assertEqual(result[-1]["t_us"], START + 86_380 * SECOND)
        self.assertTrue(all(d["reason"] == "no_book" and d["size"] == 2_000_000 for d in result))
        self.assertEqual(len({(d["t_us"], d["side"]) for d in result}), len(result))


if __name__ == "__main__":
    unittest.main()

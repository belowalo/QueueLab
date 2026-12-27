"""Run explicitly against 02 and 03 with PYTHONPATH=src."""
import unittest
from itertools import takewhile

from oracle import CARDS, RULES, reversal, transition
from queuelab import book, replay

DAY = "2024-01-01"
SYMBOL = "BTCUSDT"
START = 1_704_067_200_000_000
T = START + 40_000_000
SCALE = 100_000_000


def changes(batches, anchor=T):
    row = 0
    for offset, snapshot, updates in batches:
        for side, price, qty in updates:
            row += 1
            yield dict(symbol=SYMBOL, day=DAY, row=row, local_us=anchor + offset,
                       exchange_us=anchor + offset, side=side, px=price * SCALE,
                       qty=qty, snapshot=snapshot)


def trade(offset, side, price, qty, row=1):
    return dict(symbol=SYMBOL, day=DAY, row=row, local_us=T + offset,
                exchange_us=T + offset, side=side, px=price * SCALE, qty=qty, trade_id=str(row))


def spell(side, size, q, steps=(), *, tie=False, branch=None):
    passive, opposite, sign = ("bid", "ask", 1) if side == "buy" else ("ask", "bid", -1)
    resting, taking, terminal = 10000 - sign, 10000 + sign, 10000 + 3 * sign
    initial = [(passive, resting, q), (opposite, taking, 10)]
    if branch and branch.startswith("through"):
        initial.append((passive, resting - sign, 20))
    batches = [(-100_000, True, initial), (100_000, False, [initial[0]])]
    trades = []
    for i, (remaining, printed) in enumerate(steps, 1):
        offset = i * 500_000
        batches.append((offset, False, [(passive, resting, remaining)]))
        if printed:
            receipt = offset - (500_000 if tie else 0)
            trades.append(trade(receipt, "sell" if side == "buy" else "buy", resting, printed))
    if branch and branch.startswith("through"):
        batches += [(500_000, False, [(passive, resting, 0), (opposite, taking, 0),
                                      (opposite, terminal, 10)]),
                    (600_000, False, [(opposite, terminal, 10)])]
        if branch != "through_unexplained_delete":
            trades.append(trade(500_000, "sell", resting - 1, 1))
    elif branch == "epoch_reset":
        batches.append((500_000, True, initial))
    if branch == "missing_sweep_level":
        batches.append((1_600_000, False, [initial[0]]))
    if branch not in ("end_of_file", "epoch_reset"):
        terminal_qty = 1 if branch == "missing_sweep_level" else 10
        batches += [(2_600_000, False, [(opposite, taking, 0), (opposite, terminal, terminal_qty)]),
                    (4_100_000, False, [(opposite, terminal, terminal_qty)]),
                    (5_100_000, False, [(opposite, terminal, terminal_qty)]),
                    (5_200_000, False, [(opposite, terminal, terminal_qty)]),
                    (6_200_000, False, [(opposite, terminal, terminal_qty)])]
        if branch and branch.startswith("through"):
            batches.insert(4, (1_600_000, False, [(opposite, terminal, 10)]))
    books = list(book.iter_books(changes(batches)))
    decision = dict(symbol=SYMBOL, day=DAY, t_us=T, side=side, epoch=1, input_end_us=T - 100_000,
                    batch=1, age_us=100_000, size=size, bid_px=9999 * SCALE,
                    ask_px=10001 * SCALE, mid2=20000 * SCALE, eligible=True, reason="")
    return decision, books, trades


class Adapter(unittest.TestCase):
    def paired(self, decision, outcomes):
        pairs = {(row["action"], row["rule"]): row for row in outcomes}
        self.assertEqual(len(outcomes), 6)
        self.assertEqual(set(pairs), {(action, rule) for action in ("join", "cross") for rule in RULES})
        for row in outcomes:
            self.assertEqual({key: row[key] for key in decision}, decision)
        return [pairs["cross", rule] for rule in RULES], [pairs["join", rule] for rule in RULES]

    def check_costs(self, card, decision, outcomes):
        cross, joins = self.paired(decision, outcomes)
        self.assertEqual([r["cost_bp"] for r in cross], [card["cross"]] * 3)
        self.assertEqual([r["cost_bp"] for r in joins], card["join"])
        self.assertEqual([r["fill_qty"] for r in joins], card["fills"])
        self.assertEqual([r["fill_qty"] for r in cross], [0] * 3)
        for row in outcomes:
            self.assertEqual(row["fill_qty"] + row["sweep_qty"], decision["size"])
            self.assertFalse(row["censor_reason"])
            self.assertGreaterEqual(row["label_ready_us"], row["arrival_us"])
        self.assertEqual(reversal(cross[0]["cost_bp"], [r["cost_bp"] for r in joins]), card["D"])

    def test_spells_from_atomic_changes(self):
        for card in CARDS["spells"]:
            with self.subTest(case=card["id"]):
                d, b, t = spell(card["side"], card["size"], card["q"], card["steps"])
                self.check_costs(card, d, replay.evaluate(d, b, t))

    def test_ties_and_shift_keep_key(self):
        golden = CARDS["spells"][0]
        d, b, t = spell("buy", 1, 10, golden["steps"], tie=True)
        for card in CARDS["ties"]:
            with self.subTest(mode=card["mode"]):
                self.check_costs(card, d, replay.evaluate(d, b, t, ties=card["mode"]))
        self.check_costs(CARDS["ties"][1], d, replay.evaluate(d, b, t, shift_us=100_000))
        self.check_costs(CARDS["ties"][0], d, replay.evaluate(d, b, t, shift_us=-100_000))

    def test_through_and_symmetric_censor(self):
        for card in CARDS["through"]:
            with self.subTest(case=card["mode"]):
                d, b, t = spell("buy", 2, 4, branch="through_" + card["mode"])
                self.check_costs(card, d, replay.evaluate(d, b, t, through_price=card["mode"]))
        d, b, t = spell("buy", 2, 4, branch="through_unexplained_delete")
        for card in CARDS["through"]:
            with self.subTest(unexplained_delete=card["mode"]):
                self.check_costs(card, d, replay.evaluate(d, b, t, through_price=card["mode"]))
        for branch, reason in zip(CARDS["censored"], ("insufficient_depth", "reset", "end_of_file")):
            with self.subTest(case=branch):
                d, b, t = spell("buy", 2, 4, branch=branch)
                outcomes = replay.evaluate(d, b, t)
                self.paired(d, outcomes)
                self.assertEqual({r["censor_reason"] for r in outcomes}, {reason})
                self.assertTrue(all(r["cost_bp"] is None and r["label_ready_us"] is None for r in outcomes))

    def test_transition_parity(self):
        for q in range(7):
            for q_next in range(7):
                for trade_qty in range(8):
                    for ahead in range(q + 1):
                        for rule in RULES:
                            inputs = (q, q_next, trade_qty, ahead, 2, rule)
                            self.assertEqual(replay.transition(*inputs), transition(*inputs), inputs)

    def test_all_day_volume_control(self):
        batches = [(-100_000, True, [("bid", 9999, 19), ("ask", 10001, 50)]),
                   (100_000, False, [("bid", 9999, 5)])]
        tapes = [trade(100_000, "sell", 9999, 22), trade(100_000, "sell", 9998, 11, row=2)]
        rows = list(replay.reconcile_intervals(book.iter_books(changes(batches)), tapes))
        touches = [touch for row in rows for touch in row["touches"]]
        self.assertEqual([sum(t[key] for t in touches) for key in ("M", "T")], CARDS["pilot"]["at_touch"])
        self.assertEqual(sum(r["unmatched_qty"] for r in rows), CARDS["pilot"]["unmatched"])
        self.assertEqual(sum(r["total_trade_qty"] for r in rows), 33)

    def test_future_leak_sentinel_and_utc_grid(self):
        sentinel = CARDS["sentinel"]
        qty = 20_000_000
        baseline = list(zip(("bid", "ask"), sentinel["baseline"], (qty, qty)))
        replace = [(s, p, 0) for s, p, _ in baseline]
        replace += list(zip(("bid", "ask"), sentinel["mutated"], (qty, qty)))
        def stream(mutated):
            for sec in range(43):
                updates = baseline
                if mutated and sec >= sentinel["mutate_s"][0]:
                    updates = replace if sec == sentinel["mutate_s"][0] else replace[2:]
                    if sec == sentinel["mutate_s"][1]:
                        updates = [(side, price, qty * 2) for side, price, qty in updates]
                yield sec * 1_000_000, sec == 0, updates

        def grid(mutated, spacing=10):
            return book.decisions(book.iter_books(changes(stream(mutated), START)),
                                  SYMBOL, DAY, spacing_s=spacing)
        before = list(takewhile(lambda d: d["t_us"] <= T, grid(False)))
        after = list(takewhile(lambda d: d["t_us"] <= T, grid(True)))
        self.assertEqual(before, after)
        self.assertEqual(len(before), 10)
        first_after = lambda mutated: next(d for d in grid(mutated) if d["t_us"] > T)
        self.assertNotEqual(first_after(False)["bid_px"], first_after(True)["bid_px"])
        for d in before[-2:]:
            self.assertTrue(d["eligible"])
            self.assertEqual(d["input_end_us"], START + sentinel["last_allowed_s"] * 1_000_000)
            self.assertEqual((d["bid_px"], d["ask_px"]), tuple(p * SCALE for p in sentinel["baseline"]))
        for spacing, total in zip((10, 20), CARDS["pilot"]["scheduled"]):
            self.assertEqual(sum(1 for _ in grid(False, spacing)), total // 3)

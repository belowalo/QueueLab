import copy
import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from fixture import book, decision, exact_json, golden, trade
from queuelab import replay


def arms(outcomes, action):
    return {row["rule"]: row for row in outcomes if row["action"] == action}


def run(books, trades=(), **kwargs):
    return replay.evaluate(decision(), books, trades, horizon_s=0.4, **kwargs)


class TransitionTests(unittest.TestCase):
    def test_exact_conservation(self):
        randomizer = random.Random(3)
        for _ in range(2_000):
            q, q_next, prints = (randomizer.randrange(30) for _ in range(3))
            ahead = Fraction(randomizer.randrange(q * 7 + 1), 7)
            remaining = Fraction(randomizer.randrange(40), 7)
            for rule in replay.RULES:
                base = replay.transition(q, q_next, prints, ahead, remaining, rule)
                stress = replay.transition(q, q_next, prints, ahead, remaining, rule,
                                           excess="all_eligible")
                for step in (base, stress):
                    self.assertEqual(q - step["M"] - step["C"] + step["A"], q_next)
                    self.assertEqual(step["M"] + step["U"], prints)
                    self.assertEqual(step["remaining"] + step["fill"], remaining)
                    self.assertLessEqual(0, step["ahead"])
                    self.assertLessEqual(step["ahead"], q_next)
                self.assertLessEqual(base["fill"], stress["fill"])
                self.assertEqual(base["ahead"], stress["ahead"])

    def test_cancels_do_not_fill(self):
        for rule in replay.RULES:
            self.assertEqual(replay.transition(10, 0, 0, 10, 1, rule)["fill"], 0)
            self.assertEqual(replay.transition(10, 10, 10, 0, 1, rule)["fill"], 1)

    def test_exact_proportional_partial(self):
        step = replay.transition(3, 2, 0, 2, 1, "proportional")
        self.assertEqual(step["ahead"], Fraction(4, 3))
        step = replay.transition(2, 0, 2, step["ahead"], 1, "proportional")
        self.assertEqual(step["fill"], Fraction(2, 3))


class ReplayTests(unittest.TestCase):
    def test_viewer_golden_and_fixture(self):
        d, books, prints = golden()
        original = copy.deepcopy((d, books, prints))
        outcomes = replay.evaluate(d, books, prints, horizon_s=0.4)
        self.assertEqual(len(outcomes), 6)
        joins = arms(outcomes, "join")
        crosses = arms(outcomes, "cross")
        self.assertEqual([row["fill_qty"] for row in joins.values()], [1, 0, 0])
        self.assertEqual(joins["proportional"]["trace"][3]["ahead"], Fraction(50, 9))
        for rule, row in joins.items():
            print_step = row["trace"][4]
            self.assertEqual((print_step["q_next"], print_step["M"], print_step["C"]), (5, 5, 0))
            self.assertEqual(row["fill_qty"] + row["sweep_qty"], 1)
            self.assertEqual(row["label_ready_us"], 1_600_000)
            self.assertEqual(row["censor_reason"], "")
            self.assertEqual(crosses[rule]["vwap"], 102)
        self.assertLess(joins["front"]["cost_bp"], crosses["front"]["cost_bp"])
        self.assertGreater(joins["back"]["cost_bp"], crosses["back"]["cost_bp"])
        self.assertEqual((d, books, prints), original)
        encoded = json.loads(json.dumps(list(joins.values()), default=exact_json))
        fixture = json.loads(Path(__file__).with_name("golden_trace.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["outcomes"], encoded)

    def test_sell_reflection(self):
        d, books, prints = golden()
        buys = replay.evaluate(d, books, prints, horizon_s=0.4)
        mirror_side = {"bid": "ask", "ask": "bid"}
        mirrored = [
            dict(b, bids=tuple((202 - p, q) for p, q in b["asks"]),
                 asks=tuple((202 - p, q) for p, q in b["bids"]),
                 changes=tuple((mirror_side[s], 202 - p, q) for s, p, q in b["changes"]))
            for b in books
        ]
        sells = replay.evaluate(decision("sell"), mirrored,
                                [dict(t, px=202 - t["px"], side="buy") for t in prints],
                                horizon_s=0.4)
        for buy, sell in zip(buys, sells):
            for key in ("cost_bp", "markout_bp", "fill_qty", "sweep_qty", "censor_reason"):
                self.assertEqual(buy[key], sell[key])

    def test_unchanged_levels_and_excess(self):
        books = [book(-1, 1), book(100_000, 2), book(300_000, 3),
                 book(600_000, 4), book(1_600_000, 5)]
        base = arms(run(books, [trade(200_000, qty=11)]), "join")
        stress = arms(run(books, [trade(200_000, qty=11)], excess="all_eligible"), "join")
        self.assertEqual(base["front"]["fill_qty"], 0)
        self.assertEqual(stress["front"]["fill_qty"], 1)
        step = base["front"]["trace"][2]
        self.assertEqual(tuple(step[key] for key in ("M", "U", "C", "A")), (10, 1, 0, 10))

    def test_price_move_at_arrival_and_walk(self):
        asks = ((103, 1), (104, 2))
        books = [book(-1, 1), book(200_000, 2, bids=((101, 4),), asks=asks),
                 book(1_200_000, 3, bids=((101, 4),), asks=asks)]
        outcomes = replay.evaluate(decision(size=2), books, [], fee_bp=2)
        for row in outcomes:
            self.assertEqual(row["arrival_us"], 200_000)
            self.assertEqual(row["vwap"], Fraction(207, 2))
            self.assertEqual(row["cost_bp"], Fraction(25_000, 101) + 2)
            self.assertEqual(row["markout_bp"], Fraction(-15_000, 101))
            self.assertEqual(row["sweep_qty"], 2)
        self.assertEqual(outcomes[1]["trace"][1]["reason"], "missed_join")

    def test_arrival_and_cancel_ties(self):
        books = [book(-1, 1), book(100_000, 2), book(300_000, 3),
                 book(500_000, 4), book(600_000, 5), book(1_600_000, 6)]
        at_arrival = [trade(100_000, qty=11)]
        at_cancel = [trade(600_000, qty=11)]
        for prints, expected in ((at_arrival, (0, 1)), (at_cancel, (1, 0))):
            actual = []
            for ties in ("prints_first", "depth_first"):
                row = arms(run(books, prints, ties=ties, excess="all_eligible"), "join")["front"]
                actual.append(row["fill_qty"])
            self.assertEqual(tuple(actual), expected)
        row = arms(run(books, [trade(700_000, qty=11)], shift_us=-100_000,
                       excess="all_eligible"), "join")["front"]
        self.assertEqual(row["fill_qty"], 1)
        row = arms(run(books, [trade(550_000, qty=11)],
                       excess="all_eligible"), "join")["front"]
        self.assertEqual(row["fill_qty"], 1)

    def test_through_price_switch_and_disappearance_race(self):
        books = [book(-1, 1), book(100_000, 2),
                 book(200_000, 3, bids=((99, 10),), changes=(("bid", 100, 0),)),
                 book(250_000, 4, changes=(("bid", 100, 10),)),
                 book(300_000, 5), book(1_300_000, 6)]
        for prints in ([trade(200_000, px=99)], []):
            base = arms(run(books, prints + [trade(300_000, 2, qty=11)],
                            excess="all_eligible"), "join")["front"]
            stress = arms(run(books, prints, through_price="fill"), "join")["front"]
            self.assertEqual((base["fill_qty"], base["sweep_qty"]), (0, 1))
            self.assertEqual(base["trace"][-1]["local_us"], 300_000)
            self.assertEqual((stress["fill_qty"], stress["sweep_qty"]), (1, 0))

    def test_known_price_off_touch(self):
        books = [book(-1, 1), book(100_000, 2),
                 book(200_000, 3, bids=((101, 10), (100, 10)), changes=(("bid", 101, 10),)),
                 book(300_000, 4, bids=((101, 10), (100, 1)), changes=(("bid", 100, 1),)),
                 book(400_000, 5, bids=((101, 10), (100, 1))),
                 book(1_400_000, 6, bids=((101, 10), (100, 1)))]
        row = arms(run(books, [trade(400_000, qty=2)], excess="all_eligible"), "join")["front"]
        self.assertEqual(row["fill_qty"], 1)

    def test_symmetric_censor_preserves_partials(self):
        books = [book(-1, 1), book(100_000, 2), book(200_000, 3, bids=((100, 1),)),
                 book(300_000, 4, bids=((100, 1),)), book(400_000, 5, epoch=2)]
        outcomes = replay.evaluate(decision(size=2), books, [trade(300_000, qty=2)],
                                   excess="all_eligible")
        self.assertEqual({row["censor_reason"] for row in outcomes}, {"reset"})
        self.assertEqual({row["cost_bp"] for row in outcomes}, {None})
        self.assertEqual({row["label_ready_us"] for row in outcomes}, {None})
        self.assertEqual(arms(outcomes, "join")["front"]["fill_qty"], 1)
        self.assertEqual(arms(outcomes, "cross")["front"]["sweep_qty"], 2)
        self.assertEqual({row["censor_reason"] for row in run(books[:-1])}, {"end_of_file"})

    def test_insufficient_sweep_and_stale(self):
        books = [book(-1, 1), book(100_000, 2, asks=((102, 1),))]
        rows = replay.evaluate(decision(size=2), books, [])
        self.assertEqual({row["censor_reason"] for row in rows}, {"insufficient_depth"})
        self.assertEqual(rows[0]["sweep_qty"], 1)
        rows = run([book(-1, 1), book(2_000_000, 2)])
        self.assertEqual({row["censor_reason"] for row in rows}, {"stale"})

    def test_zero_latency_and_ineligible(self):
        books = [book(-1, 1), book(0, 2), book(1_000_000, 3)]
        rows = replay.evaluate(decision(), books, [], horizon_s=0, send_us=0, cancel_us=0)
        self.assertEqual({(r["arrival_us"], r["expiry_us"], r["sweep_qty"]) for r in rows}, {(0, 0, 1)})
        self.assertEqual(replay.evaluate(dict(decision(), eligible=False), [], []), [])


class AuditTests(unittest.TestCase):
    def test_both_touches_once_under_shifts_and_ties(self):
        books = [book(-1, 1), book(100, 2), book(200, 3), book(300, 4)]
        prints = [trade(-30, 1, 1), trade(80, 2, 12),
                  trade(90, 3, 4, 102, "buy"), trade(100, 4, 3, 101),
                  trade(400, 5, 5)]
        for ties, target in (("prints_first", 2), ("depth_first", 3)):
            ledger = list(replay.reconcile_intervals(iter(books), iter(prints),
                                                     shift_us=20, ties=ties))
            self.assertEqual(sum(r["total_trade_qty"] for r in ledger), 25)
            self.assertEqual(sum(r["unmatched_qty"] for r in ledger), 4)
            row = next(r for r in ledger if r["batch"] == target)
            self.assertEqual((row["touches"][0]["T"], row["touches"][0]["M"]), (12, 10))
            self.assertEqual(sum(t["M"] for r in ledger for t in r["touches"]), 14)

    def test_reset_never_supplies_matched_support(self):
        rows = list(replay.reconcile_intervals([book(0, 1), book(100, 2, epoch=2)], [trade(50)]))
        self.assertEqual(rows[0]["reason"], "reset")
        self.assertEqual((rows[0]["touches"][0]["T"], rows[0]["touches"][0]["M"]), (5, 0))


if __name__ == "__main__":
    unittest.main()


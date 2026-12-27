from copy import deepcopy
from fractions import Fraction
import unittest

from queuelab import book, replay
from queuelab.pilot import SCENARIOS, Window, assemble, assess, feature_reason, run_tape

START = 1704067200000000
U = 1_000_000


class PilotTests(unittest.TestCase):
    def test_strict_samples_and_bilateral_depth(self):
        depth = dict(valid=True, epoch=1, bids=[None] * 10, asks=[None] * 10)
        decision = dict(t_us=START + 40 * U, epoch=1)
        times = [START + i * 100_000 for i in range(401)]
        books = [dict(depth, local_us=when) for when in times]
        books[-1] = dict(depth, valid=False)
        self.assertEqual(feature_reason(decision, books, times, START), "")
        books[-2] = dict(books[-2], asks=[None] * 9)
        self.assertEqual(feature_reason(decision, books, times, START), "feature_top_ten")

    def test_window_gaps_and_equal_time(self):
        records = (dict(local_us=t) for t in (1, 1, 3, 7, 30))
        window = Window(records)
        self.assertEqual([r["local_us"] for r in window.through(0, 3)], [1, 1, 3])
        self.assertEqual([r["local_us"] for r in window.through(3, 8)], [3, 7])
        self.assertEqual(window.through(9, 29), [])

    def test_exact_materiality_and_common_cost(self):
        decision = dict(symbol="BTCUSDT", day="2024-01-01", t_us=START, side="buy")
        rows = [dict(decision, rule=rule, action=action, cost_bp=0, censor_reason="",
                     label_ready_us=START+U) for rule in replay.RULES for action in ("cross", "join")]
        rows[1]["cost_bp"] = Fraction(-1, 20)
        rows[-1]["cost_bp"] = Fraction(1, 19)
        self.assertFalse(assemble(decision, rows)[1])
        rows[1]["cost_bp"] = Fraction(-1, 19)
        self.assertTrue(assemble(decision, rows)[1])
        rows[0]["cost_bp"] = 1
        with self.assertRaisesRegex(ValueError, "crossing cost"):
            assemble(decision, rows)

    def test_denominator_gates(self):
        tape = dict(symbol="BTCUSDT", hourly=[dict(scheduled=100)],
                    volume=dict(M=95, T=100), scenarios={
                        name: dict(D_positive=60, complete=70, retained=36) for name in SCENARIOS
                    })
        self.assertEqual(assess([tape] * 3)["disposition"], "SUPPORT_ONLY")
        tape["scenarios"]["plus_100ms"]["retained"] = 35
        self.assertEqual(assess([tape] * 3)["disposition"], "SWITCH")
        tape["scenarios"]["base"]["D_positive"] = 0
        result = assess([tape] * 3)
        self.assertIsNone(result["retention"]["plus_100ms"])
        self.assertEqual(result["disposition"], "SWITCH")
        other = deepcopy(tape)
        other["symbol"] = "ETHUSDT"
        tape["volume"] = dict(M=1000, T=1000)
        other["volume"] = dict(M=80, T=100)
        self.assertEqual(assess([tape, other])["disposition"], "BLOCKED")
        other["volume"] = dict(M=0, T=0)
        self.assertEqual(assess([tape, other])["disposition"], "BLOCKED")

    def test_full_grid_on_bounded_one_shot_partition(self):
        changes = []
        trades = []
        symbol, day = "BTCUSDT", "2024-01-01"
        for second in range(51):
            when = START + second * U
            for side, prices in (("bid", range(90, 100)), ("ask", range(101, 111))):
                for px in prices:
                    changes.append(dict(symbol=symbol, day=day, local_us=when, exchange_us=when,
                                        row=len(changes) + 1, snapshot=second == 0, px=px, side=side,
                                        qty=book.SIZE[symbol] * 101))
            trades.append(dict(symbol=symbol, day=day, local_us=when, px=99, side="sell", qty=1))
        result = run_tape(iter(changes), iter(trades), symbol, day, START, 5, 10,
                          trade_end=START + 50 * U)
        self.assertEqual(sum(h["scheduled"] for h in result["hourly"]), 17_280)
        self.assertEqual(result["scenarios"]["base"]["complete"], 4)
        self.assertEqual(result["scenarios"]["base"]["censored:end_of_file"], 2)
        self.assertEqual(result["hourly"][0]["book_excluded:stale_depth"], 708)
        self.assertLess(result["peak_window"]["books"], 30)


if __name__ == "__main__":
    unittest.main()

import unittest
from fractions import Fraction
from math import comb

from oracle import CARDS, RULES, allocations, reversal, shortfall, transition


class Standalone(unittest.TestCase):
    def test_enumerated_spells_and_costs(self):
        for card in CARDS["spells"]:
            with self.subTest(case=card["id"]):
                q0 = card["q"]
                size = card["size"]
                (with_adds, _), (after_cancel, _), (_, trade) = card["steps"]
                integer_fills = [min(size, max(0, trade - (q0 - x)))
                                 for x in allocations(q0, with_adds - q0, with_adds - after_cancel)]
                self.assertEqual(integer_fills, card["integer_fills"])
                sign = 1 if card["side"] == "buy" else -1
                cross = shortfall(card["side"], [(size, 10000 + sign)])
                self.assertEqual(cross, card["cross"])
                joins = []
                for i, rule in enumerate(RULES):
                    q = ahead = q0
                    remaining = size
                    for q_next, trade in card["steps"]:
                        out = transition(q, q_next, trade, ahead, remaining, rule)
                        self.assertEqual(q - out["M"] - out["C"] + out["A"], q_next)
                        ahead, remaining, q = out["ahead"], out["remaining"], q_next
                    fill = size - remaining
                    self.assertEqual(ahead, Fraction(card["ahead"][i]))
                    self.assertEqual(fill, card["fills"][i])
                    joins.append(shortfall(card["side"], [
                        (fill, 10000 - sign), (remaining, 10000 + 3 * sign),
                    ]))
                self.assertEqual(joins, card["join"])
                self.assertEqual(reversal(cross, joins), card["D"])

    def test_small_states(self):
        checked = 0
        for q in range(7):
            for q_next in range(7):
                for trade in range(8):
                    for ahead in range(q + 1):
                        results = [transition(q, q_next, trade, ahead, 2, rule) for rule in RULES]
                        for out in results:
                            self.assertEqual(out["M"] + out["U"], trade)
                            self.assertEqual(q - out["M"] - out["C"] + out["A"], q_next)
                            self.assertEqual(out["fill"] + out["remaining"], 2)
                            self.assertTrue(0 <= out["ahead"] <= q_next)
                            self.assertFalse(out["C"] and out["A"])
                        front, fluid, back = [out["ahead"] for out in results]
                        self.assertLessEqual(front, fluid)
                        self.assertLessEqual(fluid, back)
                        checked += 1
        self.assertEqual(checked, 1568)
        self.assertEqual(sum(allocations(10, 8, 8).values()), comb(18, 8))

    def test_transition_control_totals(self):
        for card in CARDS["controls"]:
            for rule in RULES:
                with self.subTest(case=card["id"], rule=rule):
                    out = transition(*card["inputs"], rule)
                    self.assertEqual([out[k] for k in ("M", "U", "C", "A")], card["totals"])
                    self.assertEqual([out[k] for k in ("ahead", "remaining", "fill")], card["out"])

    def test_labels_and_pilot_denominators(self):
        for cross, joins, expected in CARDS["labels"]:
            self.assertEqual(reversal(cross, joins), expected)
        card = CARDS["pilot"]
        self.assertEqual([86400 // step * 2 * 3 for step in (10, 20)], card["scheduled"])
        controls = CARDS["controls"]
        self.assertEqual([sum(c["totals"][0] for c in controls),
                          sum(c["inputs"][2] for c in controls)], [9, 12])
        self.assertEqual(Fraction(*card["at_touch"]), Fraction(19, 22))
        self.assertEqual(Fraction(*card["survival"]), Fraction(3, 5))
        self.assertEqual([len(set(card["base"]) & set(card["shifted"])),
                          len(card["base"])], card["retention"])

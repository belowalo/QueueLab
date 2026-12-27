"""Synthetic parity tests for cached Warsaw snapshots."""
import unittest

from queuelab.warsaw_book import _Replay, _iter_snapshots
from variant import _CachedReplay


def message(time, action=b"A", key=1, quantity=2, price=500,
            total=2, count=1, side=1):
    return (0, time, 0, 1, 12, price, total, quantity, key, count, side, b"2", action, 2)


class VariantTests(unittest.TestCase):
    def compare(self, rows, times):
        baseline = list(_iter_snapshots(rows, times, _Replay(0)))
        cached = list(_iter_snapshots(rows, times, _CachedReplay(0)))
        self.assertEqual(baseline, cached)
        return cached

    def test_tied_moves_reductions_and_reset_invalidate_tuples(self):
        rows = [
            message(1, b"F"), message(2, b"Y"),
            message(3, key=2, total=4, count=2),
            message(4, b"M", quantity=1, total=3, count=2),
            message(4, b"M", key=2, price=501),
            message(5, b"D", quantity=99, total=0, count=0),
            message(6, b"F"), message(6, key=3, price=501, quantity=7, total=7),
        ]
        results = self.compare(rows, range(1, 8))
        self.assertEqual(results[4]["bids"], {50000: ((1, None),), 50100: ((2, 4),)})
        self.assertEqual(results[-1]["bids"], {50100: ((7, 6),)})
        self.assertEqual(results[-1]["epoch"], 2)

    def test_validity_precedence_matches_baseline(self):
        rows = [
            message(1, b"F"),
            message(2, total=500),
            message(3, b"M", key=2, total=4, count=2),
            message(4, b"D", key=2),
            message(5, b"D", total=0, count=0),
            message(6),
            message(6, key=2, side=5),
            message(7, price=-1),
            message(8, b"F"),
            message(9, b"X"),
        ]
        results = self.compare(rows, range(1, 11))
        self.assertEqual([s["reason"] for s in results], [
            "no_observed_events", "initializing", "unresolved_reported_level",
            "unresolved_lifecycle", "unresolved_lifecycle", None, "locked_or_crossed",
            "invalid_level", "initializing", "unsupported_action",
        ])

    def test_immutable_tuples_with_detached_dictionaries(self):
        rows = [message(1, b"F"), message(2), message(4, b"M", quantity=3, total=3)]
        first, repeated, later = self.compare(rows, [3, 3, 5])
        original = first["bids"][50000]
        self.assertIs(original, repeated["bids"][50000])
        first["bids"].clear()
        self.assertEqual(repeated["bids"][50000], ((2, 2),))
        self.assertEqual(later["bids"][50000], ((3, 4),))
        self.assertEqual(original, ((2, 2),))

    def test_future_mutation_does_not_change_snapshot(self):
        prefix = [message(1, b"F"), message(2)]
        original = self.compare(prefix + [message(3, b"D", count=0, total=0)], [3])
        mutated = self.compare(prefix + [message(3, b"F"), message(3, quantity=8)], [3])
        self.assertEqual(original, mutated)


if __name__ == "__main__":
    unittest.main()


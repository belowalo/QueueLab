"""Synthetic replay fixtures for the WSELOB-2017 adapter."""
import unittest

from queuelab.warsaw_book import _Replay, _iter_snapshots, snapshots


def row(t, action=b"A", oid=1, price=500, quantity=2, total=2, count=1,
        side=1, scale=2, date=1):
    return (0, t, t + 999, date, 12, price, total, quantity, oid, count, side,
            b"2", action, scale)


def replay(rows, times, age_start=0):
    return list(_iter_snapshots(rows, times, _Replay(age_start)))


class BookTest(unittest.TestCase):
    def test_initialization_and_age(self):
        rows = [
            row(1, b"F"),
            row(2, b"Y"),
            row(3, oid=2, total=4, count=2),
            row(5, oid=3, total=6, count=3),
            row(7, b"M", quantity=1, total=5, count=3),
        ]
        before, restoring, ready, updated = replay(rows, [1, 3, 4, 8], age_start=4)
        self.assertEqual(before["reason"], "no_observed_events")
        self.assertEqual(restoring["reason"], "initializing")
        self.assertEqual(ready["bids"], {50000: ((2, None), (2, None))})
        self.assertEqual(updated["bids"], {50000: ((1, None), (2, None), (2, 5))})

    def test_ties_scaling_short_sell_and_deletion(self):
        rows = [
            row(1, b"F"),
            row(3, oid=1, side=5, total=5, count=2),
            row(3, oid=2, quantity=3, side=2, price=5000, scale=3, total=5, count=2),
            row(4, b"D", oid=1, quantity=800, total=3, count=1, side=5),
        ]
        before, tied, deleted = replay(rows, [3, 4, 5])
        self.assertEqual(before["asks"], {})
        self.assertEqual(tied["asks"], {50000: ((2, 3), (3, 3))})
        self.assertTrue(tied["valid"])
        self.assertEqual(deleted["asks"], {50000: ((3, 3),)})

    def test_replacement_and_order_date_key(self):
        rows = [
            row(0, b"F"), row(1),
            row(2, date=9, count=2, total=4),
            row(3, b"M", quantity=1, count=2, total=3),
            row(4, b"M", price=499),
            row(5, b"M", price=499, quantity=5, total=5),
        ]
        reduced, moved, increased = replay(rows, [4, 5, 6])
        self.assertEqual(reduced["bids"], {50000: ((1, 1), (2, 2))})
        self.assertEqual(moved["bids"], {49900: ((2, 4),), 50000: ((2, 2),)})
        self.assertEqual(increased["bids"][49900], ((5, 5),))

    def test_non_displayed_invalid_price_and_reset(self):
        rows = [
            row(1, b"F"), row(2, price=0), row(3, b"M", price=600, side=2),
            row(4, oid=4, price=60001, scale=5),
            row(5, b"F"), row(6, oid=2),
        ]
        hidden, shown, invalid, reset, recovered = replay(rows, [3, 4, 5, 6, 7])
        self.assertEqual(hidden["bids"], {})
        self.assertTrue(hidden["valid"])
        self.assertEqual(shown["asks"], {60000: ((2, 3),)})
        self.assertEqual(invalid["reason"], "invalid_level")
        self.assertEqual(reset["reason"], "initializing")
        self.assertEqual(reset["asks"], {})
        self.assertEqual(recovered["epoch"], shown["epoch"] + 1)
        self.assertTrue(recovered["valid"])

    def test_aggregate_independence_and_scoped_recovery(self):
        rows = [
            row(1, b"F"), row(2, total=999, count=2),
            row(3, oid=2, price=700, side=2),
            row(4, b"M", total=2, count=2),
            row(5, b"M"),
        ]
        snapshots_bad = replay(rows, range(2, 7))
        snapshots_clean = replay([rows[0], row(2), rows[2], row(4, b"M"), rows[4]],
                                 range(2, 7))
        for bad, clean in zip(snapshots_bad, snapshots_clean):
            self.assertEqual(bad["bids"], clean["bids"])
            self.assertEqual(bad["asks"], clean["asks"])
        self.assertEqual([s["reason"] for s in snapshots_bad[1:]], [
            "unresolved_reported_level", "unresolved_reported_level",
            "unresolved_reported_level", None,
        ])

    def test_lifecycle_requires_empty_confirmation(self):
        rows = [row(1, b"F"), row(2), row(3, b"M", oid=2, total=4, count=2),
                row(4, b"D", oid=2), row(5, b"D", total=0, count=0)]
        problem, nonempty, empty = replay(rows, [4, 5, 6])
        self.assertEqual(problem["bids"][50000], ((2, None), (2, 2)))
        self.assertEqual(nonempty["reason"], "unresolved_lifecycle")
        self.assertTrue(empty["valid"])
        self.assertEqual(empty["bids"], {})

    def test_prefix_mutation_and_detached_output(self):
        prefix = [row(1, b"F"), row(3)]
        original = prefix + [row(4, b"D", total=0, count=0), row(5, b"F")]
        changed = prefix + [row(4, oid=2, price=-10), row(4, b"F")]
        expected = replay(original, [3, 4, 4])
        self.assertEqual(expected, replay(changed, [3, 4, 4]))
        self.assertEqual(expected, replay(prefix, [3, 4, 4]))
        expected[1]["bids"].clear()
        self.assertEqual(expected[2]["bids"], {50000: ((2, 3),)})

    def test_cross_timestamp_reprice_has_no_lookahead(self):
        rows = [
            row(1, b"F"), row(2),
            row(3, b"D", total=99, count=1),
            row(4, b"A", price=499),
            row(5, b"A", oid=2),
        ]
        before_delete, at_add, after_add, recovered = replay(rows, [3, 4, 5, 6])
        self.assertEqual(before_delete["bids"], {50000: ((2, 2),)})
        self.assertEqual(at_add["bids"], {})
        self.assertEqual(at_add["reason"], "unresolved_reported_level")
        self.assertEqual(after_add["bids"], {49900: ((2, 4),)})
        self.assertEqual(after_add["reason"], "unresolved_reported_level")
        self.assertTrue(recovered["valid"])

    def test_request_validation(self):
        with self.assertRaises(TypeError):
            replay([], [1.2])
        with self.assertRaises(ValueError):
            replay([], [2, 1])
        with self.assertRaises(ValueError):
            list(snapshots("20170111", [1]))
        with self.assertRaises(ValueError):
            replay([row(2), row(1)], [3])

    def test_cross_recovers_when_executable_levels_clear(self):
        rows = [row(0, b"F"), row(1), row(2, oid=2, side=2),
                row(3, b"D", oid=2, side=2, total=0, count=0)]
        crossed, resolved = replay(rows, [3, 4])
        self.assertEqual(crossed["reason"], "locked_or_crossed")
        self.assertTrue(resolved["valid"])


if __name__ == "__main__":
    unittest.main()


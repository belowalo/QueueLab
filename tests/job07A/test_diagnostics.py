"""Minimized invented fixtures for the WSELOB-2017 reconciliation rules."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/07A"))
from diagnostics import Position, Row, audit, grid, peg_destination, report_grid, solve_order


DAY = "20170102"
START, *_, END = grid(DAY)
PRICE = 1000


def row(i, t, action, order, qty, total, count, *, price=PRICE, kind=b'2', side=1):
    return Row(i, t, 0, 0, 1, price, total, qty, order, count, side, kind, action, 2)


def session(*events):
    initial = row(0, START - 100, b'F', 0, 0, 0, 0)
    trailing = row(len(events) + 1, END + 1, b'A', 99, 2, 2, 1, price=PRICE + 100)
    return [initial, *events, trailing]


class ReconstructionTests(unittest.TestCase):
    def test_tied_delete_add_valid_witness_reverses_archive(self):
        t = START + 1
        result = audit(session(
            row(1, START - 1, b'A', 1, 5, 5, 1),
            row(2, t, b'D', 1, 5, 7, 1),
            row(3, t, b'A', 2, 7, 12, 2),
        ), DAY)
        self.assertEqual(result["counts"]["volume_errors"], 2)
        self.assertEqual(result["counts"]["count_errors"], 2)
        self.assertEqual(result["counts"]["errors_equivalent"], 2)
        self.assertEqual(result["witnesses"][0]["witness"], (3, 2))
        self.assertEqual(result["validated_policy"]["intervals"], [])
        self.assertEqual(result["raw_policy"]["grid"]["start_utc_ns"], grid(DAY)[:-1])

    def test_tied_delete_modify_and_deletion_quantity_are_independent(self):
        t = START + 1
        result = audit(session(
            row(1, START - 2, b'A', 1, 5, 5, 1),
            row(2, START - 1, b'A', 2, 7, 12, 2),
            row(3, t, b'D', 1, 12, 3, 1),
            row(4, t, b'M', 2, 3, 8, 2),
        ), DAY)
        self.assertEqual(result["counts"]["errors_equivalent"], 2)
        self.assertEqual(result["counts"]["delete_qty_differs"], 1)
        self.assertEqual(result["witnesses"][0]["witness"], (4, 3))

    def test_pegged_tie_uses_destination_report(self):
        a = row(1, START - 4, b'A', 1, 5, 5, 1)
        old = row(2, START - 3, b'A', 2, 7, 12, 2, kind=b'P')
        dest = row(3, START - 2, b'A', 3, 6, 6, 1, price=PRICE + 1)
        delete = row(4, START, b'D', 2, 7, 6, 1, kind=b'P')
        add = row(5, START, b'A', 2, 7, 13, 2, price=PRICE + 1, kind=b'P')
        self.assertEqual(peg_destination(delete, add), add.level)
        self.assertIsNone(peg_destination(delete, add._replace(total=14)))
        self.assertIsNone(peg_destination(delete, add._replace(order=20)))
        self.assertIsNone(peg_destination(delete, add._replace(time=START + 2000)))
        result = audit(session(a, old, dest, delete, add), DAY)
        self.assertEqual(result["counts"]["errors_equivalent"], 1)
        self.assertEqual(result["validated_policy"]["intervals"], [])

    def test_split_peg_cannot_recover_until_paired_add_has_entered_prefix(self):
        t = grid(DAY)[1]
        base = (
            row(1, START - 4, b'A', 1, 5, 5, 1),
            row(2, START - 3, b'A', 2, 7, 12, 2, kind=b'P'),
            row(3, START - 2, b'A', 3, 6, 6, 1, price=PRICE + 1),
            row(4, t - 1000, b'D', 2, 7, 6, 1, kind=b'P'),
        )
        add = row(5, t, b'A', 2, 7, 13, 2, price=PRICE + 1, kind=b'P')
        result = audit(session(*base, add), DAY)
        policy = result["validated_policy"]
        self.assertEqual(result["counts"]["cross_time_pegs_confirmed"], 1)
        self.assertEqual(policy["intervals"], [(t - 1000, t, base[-1].level)])
        self.assertEqual(policy["grid"]["snapshot_utc_ns"], [t])
        self.assertEqual(policy["grid"]["start_utc_ns"], [START, t])
        changed = audit(session(*base, add._replace(kind=b'2')), DAY)
        self.assertIn(t, changed["validated_policy"]["grid"]["snapshot_utc_ns"])
        self.assertIsNone(changed["validated_policy"]["intervals"][0][1])

    def test_matching_positive_aggregate_does_not_override_lifecycle(self):
        add = row(1, START, b'A', 2, 7, 7, 1)
        delete = row(2, START, b'D', 3, 7, 7, 1)
        expected = {add.identity: Position(add.level, 7, START)}
        self.assertEqual(solve_order((add, delete), {}, {add.level: (0, 0)}, expected, {})[0], "infeasible")

    def test_recovery_at_later_report_and_reset(self):
        t = grid(DAY)[2]
        result = audit(session(
            row(1, START - 1, b'A', 1, 5, 5, 1),
            row(2, START + 1, b'M', 1, 7, 11, 1),
            row(3, t, b'M', 1, 4, 4, 1),
            row(4, t + 1, b'M', 1, 2, 9, 1),
            row(5, t + 2, b'F', 0, 0, 0, 0),
        ), DAY)
        self.assertEqual(result["validated_policy"]["intervals"], [
            (START + 1, t, (1, PRICE, 2)),
            (t + 1, t + 2, (1, PRICE, 2)),
        ])
        self.assertEqual(result["validated_policy"]["grid"]["snapshot_utc_ns"], grid(DAY)[1:3])

    def test_grid_uses_strict_boundary_and_last_endpoint(self):
        times = [0, 30, 60]
        policy = report_grid(times, [(0, 30), (59, 60)], {30: False, 60: True})
        self.assertEqual(policy["snapshot_utc_ns"], [30, 60])
        self.assertEqual(policy["start_utc_ns"], [0, 30])
        self.assertEqual(policy["matched_best_level_snapshot_utc_ns"], [60])


if __name__ == "__main__":
    unittest.main()

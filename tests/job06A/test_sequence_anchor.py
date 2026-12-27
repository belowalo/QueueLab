"""Synthetic controls for snapshot availability and gap handling."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "06A"))
from sequence_anchor import SequenceAnchor


def snapshot(sequence):
    return {
        "type": "full_snapshot",
        "sequence": sequence,
        "bids": [["99", "1.5", "synthetic-bid"]],
        "asks": [["101", "2", "synthetic-ask"]],
    }


def update(sequence):
    return {"type": "received", "sequence": sequence}


class SequenceAnchorTest(unittest.TestCase):
    def test_unseeded_and_later_snapshot(self):
        state = SequenceAnchor()
        state.observe(0, update(3))
        state.observe(1, update(4))
        self.assertIsNone(state.snapshot_age_at(0))
        state.observe(2, snapshot(4))
        self.assertIsNone(state.snapshot_age_at(0))
        self.assertEqual(state.snapshot_age_at(2), 0)

    def test_stale_then_gap_then_recovery(self):
        state = SequenceAnchor()
        state.observe(0, snapshot(4))
        state.observe(1, update(4))
        state.observe(2, update(5))
        self.assertEqual(state.stale, 1)
        self.assertEqual(state.snapshot_age_at(2), 2)
        state.observe(3, update(7))
        state.observe(4, update(8))
        self.assertEqual(state.gaps, 1)
        self.assertIsNone(state.snapshot_age_at(4))
        state.observe(5, snapshot(9))
        self.assertEqual(state.snapshot_age_at(6), 1)
        state.observe(6, None)
        self.assertEqual(state.resets, 1)
        self.assertIsNone(state.snapshot_age_at(7))

    def test_reject_crossed_snapshot(self):
        state = SequenceAnchor()
        crossed = snapshot(5)
        crossed["bids"][0][0] = "102"
        state.observe(0, crossed)
        self.assertIsNone(state.snapshot_age_at(0))


if __name__ == "__main__":
    unittest.main()

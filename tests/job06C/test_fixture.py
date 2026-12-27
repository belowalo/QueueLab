"""Data-free checks for the proposed order-level versus aggregate comparison."""
import unittest


def view(initial, messages, anchor_ms, batch_ms=None):
    """Return (price-level size, live order count) for a single synthetic level."""
    depth = dict(initial)
    cutoff = anchor_ms
    if batch_ms is not None:
        # A bin released exactly at the anchor is unavailable.
        cutoff = ((anchor_ms - 1) // batch_ms) * batch_ms
    for time_ms, _, order, delta in messages:
        if time_ms >= cutoff:
            break
        depth[order] = depth.get(order, 0) + delta
    assert all(size >= 0 for size in depth.values())
    return sum(depth.values()), sum(size > 0 for size in depth.values())


def outcome(messages, order, open_ms, horizon_ms=5000):
    """Synthetic first-match label with full observation through the horizon."""
    for time_ms, kind, event_order, _ in messages:
        if event_order != order or kind == "open":
            continue
        if time_ms < open_ms or time_ms > open_ms + horizon_ms:
            continue
        if kind in {"match", "cancel", "amend"}:
            return kind == "match"
    return False


HISTORY_A = [
    (150, "open", "q", 2),
    (151, "open", "tail", 2),
    (200, "cancel", "a", -6),
    (210, "match", "b", -4),
    (215, "cancel", "tail", -2),
    (220, "match", "q", -2),
]
HISTORY_B = [
    (150, "open", "q", 2),
    (151, "open", "tail", 2),
    (200, "reduce", "c", -6),
    (210, "match", "c", -4),
    (215, "cancel", "q", -2),
    (220, "match", "tail", -2),
]


class TestFixture(unittest.TestCase):
    def test_same_aggregate_and_print_path_with_different_outcomes(self):
        a, b = {"a": 6, "b": 4}, {"c": 10}
        self.assertEqual(view(a, HISTORY_A, 150), (10, 2))
        self.assertEqual(view(b, HISTORY_B, 150), (10, 1))
        for time_ms, *_ in HISTORY_A:
            self.assertEqual(view(a, HISTORY_A, time_ms + 1)[0],
                             view(b, HISTORY_B, time_ms + 1)[0])
        prints = lambda rows: [(t, delta) for t, k, _, delta in rows if k == "match"]
        self.assertEqual(prints(HISTORY_A), prints(HISTORY_B))
        self.assertTrue(outcome(HISTORY_A, "q", 150))
        self.assertFalse(outcome(HISTORY_B, "q", 150))

    def test_batch_excludes_unreleased_state_and_anchor_tie(self):
        events = [(110, "open", "prior", 2), (151, "open", "future", 8)]
        self.assertEqual(view({"a": 10}, events, 150), (12, 2))
        self.assertEqual(view({"a": 10}, events, 150, 100), (10, 1))
        self.assertEqual(view({"a": 10}, events, 200, 100), (10, 1))
        self.assertEqual(view({"a": 10}, events, 201, 100), (20, 3))

    def test_feature_view_invariant_to_future_mutation(self):
        for batch_ms in (None, 100):
            first = view({"reuse": 10}, HISTORY_A[:2], 150, batch_ms)
            second = view({"reuse": 10}, [(150, "open", "future", 20)], 150, batch_ms)
            self.assertEqual(first, second)

    def test_partial_fill_and_horizon_ties(self):
        first = (5150, "match", "q", -1)
        cancel = (5150, "cancel", "q", -1)
        self.assertTrue(outcome([first, cancel], "q", 150))
        self.assertFalse(outcome([cancel, first], "q", 150))
        self.assertFalse(outcome([(5151, "match", "q", -1)], "q", 150))
        self.assertFalse(outcome([(200, "amend", "q", -1), first], "q", 150))


if __name__ == "__main__":
    unittest.main()

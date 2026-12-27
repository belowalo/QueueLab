"""Synthetic strict-prefix and feature-projection regressions."""
import unittest

from queuelab.warsaw_book import _Replay, _iter_snapshots
from queuelab.warsaw_targets import STEP_NS, VIEWS, feature_values
from scenarios import MS, Scenario, midnight_ns, rows

DAY = "20170102"
MIDNIGHT = midnight_ns(DAY)
DECISION = MIDNIGHT + 10 * 3600 * 10**9


def event(time, action=b"A", key=1, quantity=2, total=2, count=1, side=1, price=500):
    return (0, time, 0, 1, 12, price, total, quantity, key, count, side, b"2", action, 2)


def adapter(events):
    def snapshots(day, times):
        assert day == DAY
        return _iter_snapshots(events, times, _Replay(MIDNIGHT))
    return snapshots


def base_events(first):
    return [event(first, b"F"), event(first + 1),
            event(first + 2, key=2, side=2, price=600)]


class ScenarioTests(unittest.TestCase):
    def test_zero_delay_exact_feature_parity_and_nested_views(self):
        earlier = DECISION - STEP_NS
        provider = adapter(base_events(earlier - 10))
        previous, current = provider(DAY, (earlier, DECISION))
        expected = feature_values(current, previous)
        for view in ("aggregate", "aggregate_with_count", "order_aware"):
            observations = list(rows(DAY, [DECISION], Scenario("fixed"), provider, view))
            self.assertEqual(len(observations), 2)
            for meta, values in observations:
                self.assertEqual(meta["source_cutoff_ns"], DECISION)
                self.assertEqual(meta["flow_cutoff_ns"], earlier)
                self.assertEqual(values, {column: expected[column] for column in VIEWS[view]})
        self.assertTrue(set(VIEWS["aggregate"]) < set(VIEWS["aggregate_with_count"]))
        self.assertTrue(set(VIEWS["aggregate_with_count"]) < set(VIEWS["order_aware"]))

    def test_both_fixed_delay_endpoints_are_strict_with_ties(self):
        decision = DECISION
        start = decision - 100 * MS
        earlier = start - STEP_NS
        events = base_events(earlier - 10) + [
            event(earlier, b"M", quantity=3, total=3),
            event(earlier, b"M", quantity=4, total=4),
            event(start, b"M", quantity=7, total=7),
            event(start, b"M", quantity=9, total=9),
        ]
        result = list(rows(DAY, [decision], Scenario("fixed", 100), adapter(events)))
        meta, features = result[0]
        self.assertEqual((meta["source_cutoff_ns"], meta["flow_cutoff_ns"]), (start, earlier))
        self.assertEqual(features["bid_1_size"], 4)
        self.assertEqual(features["bid_1_net_flow"], 2)

    def test_batch_publication_boundary_and_non_aligned_phase(self):
        start = DECISION - 100 * MS
        events = base_events(start - STEP_NS - 10) + [
            event(start, b"M", quantity=3, total=3),
            event(start + 50 * MS, b"M", quantity=4, total=4),
            event(DECISION - 1, b"M", quantity=8, total=8),
        ]
        provider = adapter(events)
        aligned = list(rows(DAY, [DECISION], Scenario("batch", 100), provider))
        shifted = list(rows(DAY, [DECISION], Scenario("batch", 100, 50), provider))
        self.assertEqual(aligned[0][0]["source_cutoff_ns"], start)
        self.assertEqual(shifted[0][0]["source_cutoff_ns"], start + 50 * MS)
        self.assertEqual(aligned[0][1]["bid_1_size"], 2)
        self.assertEqual(shifted[0][1]["bid_1_size"], 3)
        publication = DECISION + 50 * MS
        batch = Scenario("batch", 100, 50)
        self.assertEqual(batch.cutoff(publication, MIDNIGHT), publication - 100 * MS)
        self.assertEqual(batch.cutoff(publication + 1, MIDNIGHT), publication)

    def test_missing_current_missing_flow_and_reset_abstain(self):
        for events, reason in (
            ([], "current:missing_history"),
            (base_events(DECISION - 1_000), "flow_start:missing_history"),
            (base_events(DECISION - STEP_NS - 1_000) + base_events(DECISION - 1_000),
             "flow_epoch_change"),
        ):
            with self.subTest(reason=reason):
                for meta, values in rows(DAY, [DECISION], Scenario("fixed"), adapter(events)):
                    self.assertEqual(meta["unavailable_reason"], reason)
                    self.assertIsNone(values)

    def test_suffix_perturbation_at_cutoff_cannot_change_features(self):
        for scenario in (Scenario("fixed"), Scenario("fixed", 100),
                         Scenario("batch", 500, 250)):
            cutoff = scenario.cutoff(DECISION, MIDNIGHT)
            prefix = base_events(cutoff - STEP_NS - 10)
            first = list(rows(DAY, [DECISION], scenario, adapter(prefix)))
            changed = prefix + [event(cutoff, b"F"), event(cutoff + 10)]
            self.assertEqual(first, list(rows(DAY, [DECISION], scenario, adapter(changed))))

    def test_rejects_future_snapshot_and_invalid_grid(self):
        def future_provider(day, times):
            for t in times:
                yield {"t_ns": t, "last_event_ns": t}
        with self.assertRaisesRegex(ValueError, "strict prefix"):
            list(rows(DAY, [DECISION], Scenario("fixed"), future_provider))
        with self.assertRaisesRegex(ValueError, "30 seconds"):
            list(rows(DAY, [DECISION, DECISION + 1], Scenario("fixed"), adapter([])))
        with self.assertRaises(ValueError):
            Scenario("batch", 100, 1)


if __name__ == "__main__":
    unittest.main()


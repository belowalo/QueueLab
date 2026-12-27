"""Fictional-only split, fit access and scoring controls."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/10D"))

from demo_transfer import equal_size, fit, row_weights, score
from transfer_split import ARMS, FAMILY, SOURCES, STEP, TARGET, AccessGate, Row, Split


class TransferChecks(unittest.TestCase):
    def setUp(self):
        self.split = Split()
        self.train = self.split.roles["train"][0]
        self.target = self.split.roles["holdout"][0]

    def rows(self, stock, day, role):
        return [
            Row(key, key[2] - 1, key[2] + STEP, (1.0, 2, 3, 0.4, 5, 1), None if role == "holdout" else i % 2)
            for i, key in enumerate(self.split.grid(stock, day, role))
        ]

    def test_preserves_six_exclusions_and_rejects_actual_instrument(self):
        days = [day for values in self.split.roles.values() for day in values]
        self.assertFalse(set(days) & set(self.split.plan["development_excluded"]))
        with self.assertRaisesRegex(ValueError, "access denied"):
            self.split.authorize("PEKAO", self.train, "train")
        with self.assertRaisesRegex(ValueError, "fictional"):
            Split(["2017-01-02"] * 151)

    def test_family_roles_and_secondary_confidence(self):
        self.assertEqual([entry[1] for entry in FAMILY.values()], [0.95] + [0.9875] * 4)
        self.assertEqual(self.split.family_slots(1, SOURCES[0], "holdout"), self.split.family_slots(5, TARGET, "holdout"))
        for study in (1, 2, 3, 4):
            with self.assertRaises(ValueError):
                self.split.family_slots(study, TARGET, "holdout")
        with self.assertRaises(ValueError):
            self.split.family_slots(3, SOURCES[0], "train")

    def test_fit_rejects_tune_future_target_and_purge_before_solver(self):
        base = self.rows(SOURCES[0], self.train, "train")[0]
        future_days = (
            self.split.roles["tune"][0],
            self.target,
            next(day for day in self.split.bounds if day not in self.split.role_by_day),
        )
        for day in future_days:
            with self.assertRaisesRegex(ValueError, "future-data fit"):
                fit(self.split, [replace(base, key=(SOURCES[0], day, *base.key[2:]))], SOURCES, (1,), 10)
        with self.assertRaisesRegex(ValueError, "access denied"):
            fit(self.split, [replace(base, key=(TARGET, self.train, *base.key[2:]))], SOURCES, (1,), 10)

    def test_strict_cutoff_and_ns_grid(self):
        row = self.rows(SOURCES[0], self.train, "train")[0]
        with self.assertRaisesRegex(ValueError, "strict-prefix"):
            self.split.validate([replace(row, last_event_ns=row.key[2])], "train")
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.split.validate([replace(row, end_ns=row.end_ns + 1)], "train")

    def test_duplicate_and_incomplete_rows_fail_closed(self):
        rows = self.rows(SOURCES[0], self.train, "train")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.split.validate([rows[0], *rows], "train")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.split.validate(rows[:-1], "train")

    def test_coverage_drops_slot_below_90_percent_without_refill(self):
        rows = self.rows(SOURCES[0], self.train, "train")
        unavailable = [replace(row, eligible=False, label=None) for row in rows[:121]]
        self.assertEqual(self.split.validate(unavailable + rows[121:], "train"), {})
        usable = self.split.validate(unavailable[1:] + rows[:1] + rows[121:], "train")
        self.assertEqual(len(usable[SOURCES[0], self.train]), 1080)
        shared = self.split.roles["train"][:44]
        ledger = {(stock, day): [] for stock in SOURCES for day in shared}
        self.assertEqual(self.split.common_source_dates(ledger, "train"), shared)
        ledger.pop((SOURCES[2], shared[-1]))
        with self.assertRaisesRegex(ValueError, "coverage floor"):
            self.split.common_source_dates(ledger, "train")
        with self.assertRaisesRegex(ValueError, "Target coverage floor"):
            self.split.target_dates({(TARGET, day): [] for day in self.split.roles["holdout"][:53]})

    def test_gate_stops_premature_target_reads_and_labels(self):
        gate = AccessGate(self.split)
        producer = Mock()
        with self.assertRaisesRegex(ValueError, "before model freeze"):
            gate.target_batch(producer)
        with self.assertRaisesRegex(ValueError, "before predictions"):
            gate.target_labels(producer)
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            gate.source_batch("tune", producer)
        producer.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Target labels"):
            row = self.rows(TARGET, self.target, "holdout")[0]
            self.split.validate([replace(row, label=1)], "holdout")

    def test_gate_requires_all_predictions_and_blocks_repeated_access(self):
        gate = AccessGate(self.split)
        gate.next_phase = 3  # Simulate completion of the three separately tested source stages.
        gate.lock_models({arm: "1" * 64 for arm in ARMS})
        days = self.split.roles["holdout"][:54]
        ledger = {(TARGET, day): [] for day in days}
        row = self.rows(TARGET, days[0], "holdout")[0]
        ledger[TARGET, days[0]] = [row]
        self.split.validate = Mock(return_value=ledger)
        self.assertEqual(gate.target_batch(Mock())[1], days)
        with self.assertRaisesRegex(ValueError, "repeated access"):
            gate.target_batch(Mock())
        key = row.key
        paired = {arm: {key: 0.5} for arm in ARMS}
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            gate.lock_predictions({**paired, "four": {}})
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            gate.lock_predictions({arm: {(*key[:-1], "bid"): 0.5} for arm in ARMS})
        gate.lock_predictions(paired)
        self.assertEqual(gate.target_labels(lambda: {key: 1}), {key: 1})
        with self.assertRaisesRegex(ValueError, "repeated access"):
            gate.target_labels(Mock())

    def test_size_match_and_equal_stock_then_date_weight(self):
        first, second = self.split.roles["train"][:2]
        usable = {
            (stock, day): self.rows(stock, day, "train")[:10 + 2 * index]
            for index, stock in enumerate(SOURCES) for day in (first, second)
        }
        matched = equal_size(usable, (first, second))
        self.assertEqual(len(matched), 20)
        self.assertEqual({row.key[0] for row in matched}, set(SOURCES))
        rows = [*usable[SOURCES[0], first], *usable[SOURCES[1], first], *usable[SOURCES[1], second]]
        weights = row_weights(rows)
        self.assertAlmostEqual(weights[:10].sum(), len(rows) / 2)
        self.assertAlmostEqual(weights[10:22].sum(), len(rows) / 4)

    def test_paired_score_preserves_sign_and_interval(self):
        target_days = self.split.roles["holdout"][:54]
        rows = [self.rows(TARGET, day, "holdout")[0] for day in target_days]
        keys = [r.key for r in rows]
        labels = dict.fromkeys(keys, 1)
        forecasts = {
            "pekao": dict.fromkeys(keys, 0.5), "four": dict.fromkeys(keys, 0.75),
            "size_matched": dict.fromkeys(keys, 0.5),
        }
        result = score(self.split, rows, forecasts, labels)
        self.assertAlmostEqual(result["pekao_minus_four"], 0.1875)
        self.assertEqual(result["five_slot"]["interval"], [0.1875, 0.1875])
        self.assertEqual(result["usable_target_dates"], 54)
        with self.assertRaisesRegex(ValueError, "label keys"):
            score(self.split, rows, forecasts, {})


if __name__ == "__main__":
    unittest.main()

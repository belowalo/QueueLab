from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unittest

SPEC = spec_from_file_location(
    "validate_split", Path(__file__).resolve().parents[2] / "research/09C/validate_split.py",
)
split = module_from_spec(SPEC)
SPEC.loader.exec_module(split)
STEP = timedelta(seconds=30)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.plan = split.load_plan()
        self.days = split.fixture_calendar()
        self.assignment = split.split_calendar(self.days, self.plan)

    def row(self, slot=1, instrument=split.PRIMARY, *, side="ask", last=False):
        day = self.days[slot - 1]
        lo, hi = split.scheduled_window(date.fromisoformat(day), self.plan)
        start = hi - STEP if last else lo
        return instrument, day, side, start, start + STEP, self.assignment.get((instrument, day))

    def check(self, rows):
        return split.validate_rows(rows, self.assignment, self.plan)

    def test_exact_blocks_and_purges_with_contemporaneous_transfer(self):
        self.assertEqual(Counter(self.assignment.values()), {
            "train": 48, "purge": 3, "tune": 20, "calibrate": 20,
            "holdout": 60, "transfer_holdout": 60,
        })
        for slot in (49, 70, 91):
            self.assertEqual(self.row(slot)[-1], "purge")
        self.assertEqual(self.row(91, split.TRANSFER)[-1], None)
        self.assertEqual(self.row(92, split.TRANSFER)[-1], "transfer_holdout")
        self.assertEqual(self.check([self.row(slot) for slot in (48, 50, 71, 92)]
                                   + [self.row(92, split.TRANSFER)]), 5)

    def test_bad_plan_variants_fail(self):
        for edit in (
            lambda p: p.update(production_access=True),
            lambda p: p.update(status="FROZEN"),
            lambda p: p.update(development_excluded=[]),
            lambda p: p["primary_blocks"][2].update(first=49),
            lambda p: p["primary_blocks"][2].update(first=51),
            lambda p: p["transfer"].update(allow_fit_or_recalibrate=True),
            lambda p: p["schedule"].update(horizon_seconds=60),
        ):
            bad = deepcopy(self.plan)
            edit(bad)
            with self.assertRaises(ValueError):
                split.check_plan(bad)

    def test_duplicate_json_field_rejected(self):
        with self.assertRaises(ValueError):
            json.loads('{"status":"DRAFT","status":"FROZEN"}', object_pairs_hook=split.unique_object)

    def test_unordered_duplicate_short_and_real_calendar_rejected(self):
        for days in (
            list(reversed(self.days)), self.days[:-1], self.days[:-1] + [self.days[-2]],
            ["2017-01-02", *self.days[1:]], ["2017-01-11", *self.days[1:]],
        ):
            with self.assertRaises(ValueError):
                split.split_calendar(days, self.plan)

    def test_wrong_role_purge_and_real_instrument_rejected(self):
        for row in (
            self.row(49), self.row(90, split.TRANSFER),
            (*self.row(92, split.TRANSFER)[:-1], "train"),
            ("PEKAO", *self.row(1)[1:]), (*self.row(92)[:-1], "calibrate"),
        ):
            with self.assertRaises(ValueError):
                self.check([row])

    def test_duplicates_and_invalid_sides(self):
        self.assertEqual(self.check([self.row(1), self.row(1, side="bid")]), 2)
        with self.assertRaises(ValueError):
            self.check([self.row(1), self.row(1)])
        with self.assertRaises(ValueError):
            self.check([self.row(1, side="unknown")])

    def test_local_window_remains_five_hours_across_dst(self):
        for month, expected in ((1, 9), (4, 8), (11, 9)):
            lo, hi = split.scheduled_window(date(2040, month, 15), self.plan)
            self.assertEqual(lo.hour, expected)
            self.assertEqual((hi - lo) // STEP, 600)
        spring = next(i for i, day in enumerate(self.days, 1) if day.startswith("2040-04"))
        winter_row, spring_row = self.row(1), self.row(spring)
        self.assertEqual(self.check([winter_row, spring_row]), 2)
        last = self.row(spring, last=True)
        shifted_end = (*last[:3], last[3]+timedelta(hours=1),
                       last[4]+timedelta(hours=1), last[5])
        with self.assertRaises(ValueError):
            self.check([shifted_end])

    def test_last_endpoint_allowed_and_invalid_times_fail(self):
        row = self.row(last=True)
        i, day, side, t, end, role = row
        self.assertEqual(self.check([row]), 1)
        for bad in (
            (i, day, side, end, end+STEP, role),
            (i, day, side, t, end+STEP, role),
            (i, day, side, t+timedelta(microseconds=1), end+timedelta(microseconds=1), role),
            (i, day, side, t.replace(tzinfo=None), end.replace(tzinfo=None), role),
        ):
            with self.assertRaises(ValueError):
                self.check([bad])

    def test_complete_key_validation_detects_shifted_or_missing_rows(self):
        sample = self.row(92, split.TRANSFER)
        instrument, day, _, start, _, role = sample
        assignments = {(instrument, day): role}
        rows = [(instrument, day, side, start + k*STEP, start + (k+1)*STEP, role)
                for k in range(600) for side in ("ask", "bid")]
        self.assertEqual(split.validate_rows(rows, assignments, self.plan, complete=True), 1200)
        with self.assertRaisesRegex(ValueError, "Incomplete scheduled"):
            split.validate_rows(rows[:-1], assignments, self.plan, complete=True)

    def test_role_overlap_rejected_even_with_corrupted_assignment(self):
        first = self.row(1)
        self.assignment[(split.PRIMARY, first[1])] = "calibrate"
        later_train = (*self.row(50)[:-1], "train")
        self.assignment[(split.PRIMARY, later_train[1])] = "train"
        with self.assertRaisesRegex(ValueError, "share information time"):
            self.check([(*first[:-1], "calibrate"), later_train])

    def test_coverage_uses_original_slots_and_inclusive_floor(self):
        known = {key: 1080 for key, role in self.assignment.items() if role != "purge"}
        primary_hold = [key for key, role in self.assignment.items() if role == "holdout"]
        for key in primary_hold[:6]:
            known[key] = 1079
        self.assertEqual(split.require_coverage(self.assignment, known, self.plan)["holdout"], 54)
        known.pop(primary_hold[6])
        with self.assertRaisesRegex(ValueError, "floor failed"):
            split.require_coverage(self.assignment, known, self.plan)

    def test_coverage_cannot_backfill_or_include_purge(self):
        for key in ((split.PRIMARY, self.days[48]), (split.TRANSFER, self.days[0])):
            with self.assertRaisesRegex(ValueError, "unplanned or purged"):
                split.require_coverage(self.assignment, {key: 1200}, self.plan)

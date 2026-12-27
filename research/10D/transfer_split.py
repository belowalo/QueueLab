"""Synthetic-only Study 5 split and access validation. No market-data input.

Method reference: Adam Marszałek (2023), WSELOB-2017 V1,
https://doi.org/10.17632/3g4mhdp899.1, CC BY 4.0
https://creativecommons.org/licenses/by/4.0/. Adapted session/key design only.
"""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import math
from pathlib import Path
import sys


PARENT = Path(__file__).resolve().parents[1] / "09C"
PARENT_FILES = {
    "split_plan.json": "e7a4fe9533f2dcf4afb8deddf3b97b2a789980d91029cff58153f4d425861885",
    "validate_split.py": "41543244287bf388d1b8908cba8632e74b803912036dea143c969b2cbacc8cf5",
}
for name, digest in PARENT_FILES.items():
    if sha256((PARENT / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Historical split dependency changed: {name}")
sys.path.insert(0, str(PARENT))
from validate_split import fixture_calendar, load_plan, parse_synthetic_day, scheduled_window
sys.path.pop(0)


SOURCES = ("SYNTH-PEKAO", "SYNTH-KGHM", "SYNTH-PKNORLEN", "SYNTH-PZU")
TARGET = "SYNTH-PKOBP"
SOURCE_ROLES = ("train", "tune", "calibrate")
ARMS = ("pekao", "four", "size_matched")
STEP = 30_000_000_000
DAILY = 1200
MIN_ROWS = 1080
FEATURE_COUNT = 6  # Compact synthetic stand-in, not the production feature allowlist.
FAMILY = {
    1: ("count_minus_order_aware", 0.95),
    2: ("prevalence_minus_count", 0.9875),
    3: ("delay_100ms_minus_clean", 0.9875),
    4: ("scratch_minus_masked_at_5pct", 0.9875),
    5: ("pekao_minus_four_source", 0.9875),
}


@dataclass(frozen=True, slots=True)
class Row:
    key: tuple  # (instrument, local ISO date, UTC ns, side)
    last_event_ns: int
    end_ns: int
    features: tuple
    label: int | None
    eligible: bool = True


class Split:
    """Validate synthetic phase/keys and issue only the dataset roles required by Study 5."""

    def __init__(self, dates=None):
        self.plan = load_plan()
        dates = fixture_calendar() if dates is None else list(dates)
        parsed = [parse_synthetic_day(day) for day in dates]
        if len(dates) != 151 or parsed != sorted(set(parsed)):
            raise ValueError("Expected exactly 151 unique ordered synthetic slots")
        self.roles = {
            role: tuple(dates[block["first"] - 1:block["last"]])
            for block in self.plan["primary_blocks"]
            if (role := block["role"]) != "purge"
        }
        self.role_by_day = {day: role for role, days in self.roles.items() for day in days}
        self.bounds = {}
        for day in dates:
            start, end = scheduled_window(date.fromisoformat(day), self.plan)
            self.bounds[day] = int(start.timestamp()) * 10**9, int(end.timestamp()) * 10**9
        ordered_roles = (*SOURCE_ROLES, "holdout")
        for first, second in zip(ordered_roles, ordered_roles[1:]):
            earlier_end = self.bounds[self.roles[first][-1]][1]
            later_lookback = self.bounds[self.roles[second][0]][0] - STEP
            if earlier_end >= later_lookback:
                raise ValueError("Information windows overlap across partitions")

    def authorize(self, instrument, day, role):
        if role not in (*SOURCE_ROLES, "holdout"):
            raise ValueError("Unsupported role")
        expected_stocks = (TARGET,) if role == "holdout" else SOURCES
        if instrument not in expected_stocks:
            raise ValueError("Instrument access denied for role")
        if self.role_by_day.get(day) != role:
            raise ValueError("Unassigned day, purge, or future-data fit")

    def grid(self, instrument, day, role):
        self.authorize(instrument, day, role)
        start, end = self.bounds[day]
        return ((instrument, day, t, side) for t in range(start, end, STEP) for side in ("ask", "bid"))

    def family_slots(self, study, instrument, role):
        """Fixture role lookup. Does not issue an access grant or a model seal."""
        if type(study) is not int or study not in FAMILY or role not in self.roles:
            raise ValueError("Unknown study or calendar role")
        if study == 5:
            allowed = (TARGET,) if role == "holdout" else SOURCES
        else:
            allowed = SOURCES[:1]
        if instrument not in allowed or (study == 3 and role != "holdout"):
            raise ValueError("Instrument or stage unavailable to study")
        return self.roles[role]

    def validate(self, rows, role):
        """Return usable sessions. Missing sessions stay missing at their assigned slots."""
        sessions = {}
        seen = set()
        for row in rows:
            instrument, day, t, side = row.key
            self.authorize(instrument, day, role)
            start, end = self.bounds[day]
            if (type(t) is not int or not start <= t < end or (t - start) % STEP
                    or side not in ("ask", "bid") or type(row.end_ns) is not int
                    or row.end_ns != t + STEP or row.end_ns > end):
                raise ValueError("Invalid side-time key or endpoint")
            if type(row.last_event_ns) is not int or not start - STEP <= row.last_event_ns < t:
                raise ValueError("Bad strict-prefix timestamp for synthetic fixture")
            if row.key in seen:
                raise ValueError("Duplicate observation key")
            seen.add(row.key)
            if type(row.eligible) is not bool or len(row.features) != FEATURE_COUNT:
                raise ValueError("Malformed feature schema or eligibility flag")
            if any(type(x) not in (int, float) or math.isinf(x) for x in row.features):
                raise ValueError("Invalid numeric feature")
            if role == "holdout":
                if row.label is not None:
                    raise ValueError("Target labels introduced before predictions")
            elif row.eligible and (type(row.label) is not int or row.label not in (0, 1)):
                raise ValueError("Eligible source row has no binary label")
            elif not row.eligible and row.label is not None:
                raise ValueError("Ineligible source row must have unknown label")
            sessions.setdefault((instrument, day), []).append(row)

        usable = {}
        for key, values in sessions.items():
            if len(values) != DAILY:
                raise ValueError(f"Incomplete session ledger: {key}")
            retained = sorted((row for row in values if row.eligible), key=lambda row: row.key)
            if len(retained) >= MIN_ROWS:
                usable[key] = retained
        return usable

    def common_source_dates(self, usable, role):
        if role not in SOURCE_ROLES:
            raise ValueError("Invalid source role")
        shared = tuple(day for day in self.roles[role] if all((stock, day) in usable for stock in SOURCES))
        if len(shared) < self.plan["minimum_dates"][role]:
            raise ValueError(f"Common source coverage floor failed: {role}")
        return shared

    def target_dates(self, usable):
        days = tuple(day for day in self.roles["holdout"] if (TARGET, day) in usable)
        if len(days) < self.plan["minimum_dates"]["transfer_holdout"]:
            raise ValueError("Target coverage floor failed")
        return days


class AccessGate:
    """Fixture guard against inadvertent target reads. Scope is in-process."""

    def __init__(self, split):
        self.split = split
        self.next_phase = 0
        self.model_digests = {}
        self.score_keys = frozenset()
        self.predictions_frozen = False

    def source_batch(self, role, producer):
        if self.next_phase >= len(SOURCE_ROLES) or SOURCE_ROLES[self.next_phase] != role:
            raise ValueError("Out-of-order or post-freeze source access")
        rows = self.split.validate(producer(role), role)
        dates = self.split.common_source_dates(rows, role)
        self.next_phase += 1
        return rows, dates

    def lock_models(self, digests):
        if self.next_phase != 3 or self.model_digests or set(digests) != set(ARMS):
            raise ValueError("Incomplete or repeated model freeze")
        if any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) for digest in digests.values()):
            raise ValueError("Malformed model digest")
        self.model_digests = dict(digests)

    def target_batch(self, producer):
        if not self.model_digests or self.next_phase != 3:
            raise ValueError("Target access before model freeze or repeated access")
        self.next_phase = -1  # A failed target read or validation also consumes the attempt.
        rows = self.split.validate(producer("holdout"), "holdout")
        dates = self.split.target_dates(rows)
        self.score_keys = frozenset(row.key for day in dates for row in rows[TARGET, day])
        self.next_phase = 4
        return rows, dates

    def lock_predictions(self, by_arm):
        if (self.next_phase != 4 or self.predictions_frozen or not self.score_keys
                or set(by_arm) != set(self.model_digests)):
            raise ValueError("Unexpected prediction stage")
        for probabilities in by_arm.values():
            if probabilities.keys() != self.score_keys or any(not 0 <= p <= 1 for p in probabilities.values()):
                raise ValueError("Unpaired or invalid predictions")
        self.predictions_frozen = True

    def target_labels(self, producer):
        if not self.predictions_frozen or self.next_phase != 4:
            raise ValueError("Target labels before predictions or repeated access")
        self.next_phase += 1
        return producer()


if __name__ == "__main__":
    split = Split()
    expected = {role: len(days) for role, days in split.roles.items()}
    print("Validated synthetic ordinal slots:", expected)
    print("Five-study family (contrast and confidence):", FAMILY)

"""09C slot layout and generated inputs for the 12A statistical dry run."""
from dataclasses import dataclass
from datetime import date
from math import ceil
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/10A"))
sys.path.insert(0, str(ROOT / "research/09C"))
from draft_models import Features, STEP_NS
from paired_eval import Key, Outcome
from validate_split import PRIMARY, fixture_calendar, load_plan, scheduled_window, split_calendar

ROLES = ("train", "tune", "calibrate", "holdout")
MISSING_SLOTS = frozenset({4, 17, 33, 55, 74, 89, 96, 112, 135, 147})
LOW_COVERAGE_SLOT = 100
SINGLE_CLASS_SLOT = 94


@dataclass(frozen=True)
class Partition:
    role: str
    features: tuple[Features, ...]
    outcomes: tuple[Outcome, ...]


@dataclass(frozen=True)
class FixtureDesign:
    starts: int
    slots: tuple[str, ...]
    schedule: tuple[tuple[Key, ...], ...]
    minimum_dates: tuple[int, ...]
    minimum_rows: int

    def roster(self, role):
        return self.schedule[ROLES.index(role)]

    @property
    def held_days(self):
        return self.slots[91:151]


def fixture_design(starts=24):
    if type(starts) is not int or not 12 <= starts <= 60:
        raise ValueError("Generated design requires 12 to 60 starts per slot")
    plan = load_plan()
    slots = tuple(fixture_calendar())
    assignment = split_calendar(slots, plan)
    schedule = []
    for role in ROLES:
        keys = []
        for day in slots:
            if assignment[PRIMARY, day] != role:
                continue
            lower, _ = scheduled_window(date.fromisoformat(day), plan)
            start_ns = int(lower.timestamp()) * 10**9
            keys.extend(Key(PRIMARY, day, start_ns + i * STEP_NS, side)
                        for i in range(starts) for side in ("ask", "bid"))
        schedule.append(tuple(keys))
    return FixtureDesign(starts, slots, tuple(schedule),
                         tuple(plan["minimum_dates"][role] for role in ROLES),
                         ceil(2 * starts * plan["schedule"]["minimum_known_fraction_per_date"]))


def partitions(design, *, held_shift=0.0):
    """Fictional order-summary vectors and depth-loss indicators; no files."""
    roles = {}
    ordinals = {day: i for i, day in enumerate(design.slots, 1)}
    for role, schedule in zip(ROLES, design.schedule, strict=True):
        features = []
        outcomes = []
        for i in range(0, len(schedule), 2 * design.starts):
            keys = schedule[i:i + 2 * design.starts]
            slot = ordinals[keys[0].session]
            rng = np.random.default_rng(120017 + slot)
            count = rng.normal(size=(len(keys), 44))
            extras = rng.normal(size=(len(keys), 70))
            logit = -.9 + .55 * count[:, 1] - .35 * count[:, 2] + .65 * extras[:, 0]
            p = 1 / (1 + np.exp(-logit))
            y = (rng.random(len(keys)) < p).astype(int)
            if slot == SINGLE_CLASS_SLOT:
                y[:] = 0
            for j, key in enumerate(keys):
                reason = None
                if slot in MISSING_SLOTS:
                    reason = "generated_session_unavailable"
                elif slot == LOW_COVERAGE_SLOT and j >= design.minimum_rows - 3:
                    reason = "generated_low_coverage"
                elif j < min(slot % 4, len(keys) - design.minimum_rows):
                    reason = "generated_reset"
                better = bool(rng.random() < .18)
                if reason:
                    outcomes.append(Outcome(key, None, unknown_reason=reason))
                    continue
                outcomes.append(Outcome(key, int(y[j]), better))
                count[j, 0] = int(key.side == "ask")
                if role == "holdout":
                    count[j, 1] += held_shift
                    extras[j, 0] -= held_shift / 2
                if (slot + j) % 13 == 0:
                    extras[j, 5] = np.nan
                if (slot + j) % 29 == 0:
                    count[j, 8] = np.nan
                features.append(Features(key, tuple(count[j]), tuple(extras[j])))
        roles[role] = Partition(role, tuple(features), tuple(outcomes))
    return roles

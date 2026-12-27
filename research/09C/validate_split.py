"""Synthetic-only validation for the Warsaw draft split. No market-data I/O."""

from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

PLAN = Path(__file__).with_name("split_plan.json")
UTC = timezone.utc
ROLES = (
    ("train", 48), ("purge", 1), ("tune", 20), ("purge", 1),
    ("calibrate", 20), ("purge", 1), ("holdout", 60),
)
DEVELOPMENT = (
    "2017-01-02", "2017-01-03", "2017-01-04",
    "2017-01-05", "2017-01-09", "2017-01-10",
)
PRIMARY, TRANSFER = "SYNTH-A", "SYNTH-B"


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON field: {key}")
        obj[key] = value
    return obj


def check_plan(plan):
    if plan["schema_version"] != 1 or plan["status"] != "DRAFT" or plan["production_access"] is not False:
        raise ValueError("Only the non-production draft is supported")
    if (plan["venue_timezone"], plan["primary_instrument"], plan["proposed_transfer_instrument"]) != (
        "Europe/Warsaw", "PEKAO", "PKOBP",
    ):
        raise ValueError("Unexpected venue or instruments")
    if tuple(plan["development_excluded"]) != DEVELOPMENT:
        raise ValueError("Development exclusion changed")
    expected = 1
    if len(plan["primary_blocks"]) != len(ROLES):
        raise ValueError("Unexpected number of split blocks")
    for block, (role, length) in zip(plan["primary_blocks"], ROLES, strict=True):
        if block != {"role": role, "first": expected, "last": expected + length - 1}:
            raise ValueError("Gap, overlap, or changed role at a split boundary")
        expected += length
    if plan["transfer"] != {
        "role": "transfer_holdout", "requires_primary_role": "holdout",
        "uses_same_venue_session_slots": True, "allow_fit_or_recalibrate": False,
    }:
        raise ValueError("Unsafe transfer policy")
    if plan["schedule"] != {
        "start_local": "10:00:00", "end_local": "15:00:00", "step_seconds": 30,
        "lookback_seconds": 30, "horizon_seconds": 30, "max_order_gap_seconds": 180,
        "sides": ["ask", "bid"], "minimum_known_fraction_per_date": 0.90,
    }:
        raise ValueError("Unexpected schedule")
    if plan["minimum_dates"] != {
        "train": 44, "tune": 18, "calibrate": 18, "holdout": 54, "transfer_holdout": 54,
    }:
        raise ValueError("Unexpected coverage requirements")
    return plan


def load_plan():
    return check_plan(json.loads(PLAN.read_text(encoding="utf-8"), object_pairs_hook=unique_object))


def parse_synthetic_day(value):
    day = date.fromisoformat(value)
    if day.isoformat() != value or day.year < 2040:
        raise ValueError("Only canonical fictional calendar dates in 2040 or later are accepted")
    return day


def fixture_calendar():
    """Weekdays on a fictional calendar, beginning in winter and crossing DST."""
    days = []
    day = date(2040, 1, 2)
    while len(days) < 151:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    return days


def split_calendar(dates, plan):
    check_plan(plan)
    parsed = [parse_synthetic_day(value) for value in dates]
    if len(parsed) != 151 or parsed != sorted(set(parsed)):
        raise ValueError("Need exactly 151 unique, ordered fixture session slots")
    return {
        (PRIMARY, dates[slot - 1]): block["role"]
        for block in plan["primary_blocks"]
        for slot in range(block["first"], block["last"] + 1)
    } | {(TRANSFER, day): "transfer_holdout" for day in dates[91:]}


def scheduled_window(day, plan):
    zone = ZoneInfo(plan["venue_timezone"])
    start = datetime.combine(day, time.fromisoformat(plan["schedule"]["start_local"]), zone)
    end = datetime.combine(day, time.fromisoformat(plan["schedule"]["end_local"]), zone)
    return start.astimezone(UTC), end.astimezone(UTC)


def validate_rows(rows, assignments, plan, *, complete=False):
    """Check roles, cutoffs and cross-role time spans of already paired fixture keys."""
    check_plan(plan)
    seen = set()
    bounds = {}
    step = timedelta(seconds=plan["schedule"]["step_seconds"])
    horizon = timedelta(seconds=plan["schedule"]["horizon_seconds"])
    lookback = timedelta(seconds=plan["schedule"]["lookback_seconds"])
    for instrument, day, side, start, end, role in rows:
        if instrument not in (PRIMARY, TRANSFER):
            raise ValueError("Real instruments cannot enter the fixture validator")
        if role == "purge" or role is None or assignments.get((instrument, day)) != role:
            raise ValueError("Unassigned, purged or incorrectly assigned row")
        expected_roles = ("train", "tune", "calibrate", "holdout") if instrument == PRIMARY else (
            "transfer_holdout",
        )
        if role not in expected_roles:
            raise ValueError("Invalid instrument role")
        if side not in plan["schedule"]["sides"] or any(
            ts.tzinfo is None or ts.utcoffset() != timedelta(0) for ts in (start, end)
        ):
            raise ValueError("Bad side or non-UTC cutoffs")
        lower, upper = scheduled_window(parse_synthetic_day(day), plan)
        if not lower <= start < upper or (start - lower) % step or end - start != horizon or end > upper:
            raise ValueError("Off-grid start, wrong horizon or cross-session endpoint")
        key = instrument, day, start, side
        if key in seen:
            raise ValueError("Duplicate side-time row")
        seen.add(key)
        first, last = bounds.get(role, (start - lookback, end))
        bounds[role] = min(first, start - lookback), max(last, end)

    earlier_end = None
    for role in ("train", "tune", "calibrate", "holdout"):
        if role not in bounds:
            continue
        first, last = bounds[role]
        if earlier_end is not None and earlier_end >= first:
            raise ValueError("Primary roles share information time")
        earlier_end = last
    if complete:
        schedule = plan["schedule"]
        expected = 0
        for (_, day), role in assignments.items():
            if role != "purge":
                lower, upper = scheduled_window(parse_synthetic_day(day), plan)
                expected += ((upper - lower) // step) * len(schedule["sides"])
        if len(seen) != expected:
            raise ValueError("Incomplete scheduled side-time key set")
    return len(seen)


def require_coverage(assignments, known_rows, plan):
    """Count usable fixture dates without replacing failed or missing slots."""
    check_plan(plan)
    planned = {key for key, role in assignments.items() if role != "purge"}
    if known_rows.keys() - planned:
        raise ValueError("Coverage supplied for unplanned or purged dates")
    dates = dict.fromkeys(plan["minimum_dates"], 0)
    schedule = plan["schedule"]
    minimum = schedule["minimum_known_fraction_per_date"]
    start, end = scheduled_window(date(2040, 1, 2), plan)
    total = int((end - start).total_seconds() // schedule["step_seconds"]) * len(schedule["sides"])
    for key in planned:
        known = known_rows.get(key, 0)
        if type(known) is not int or not 0 <= known <= total:
            raise ValueError("Invalid scheduled denominator")
        if known / total >= minimum:
            dates[assignments[key]] += 1
    if any(dates[role] < required for role, required in plan["minimum_dates"].items()):
        raise ValueError("Usable-date floor failed")
    return dates



if __name__ == "__main__":
    rules = load_plan()
    assignments = split_calendar(fixture_calendar(), rules)
    print(f"DRAFT synthetic assignment verified: {len(assignments)} instrument-session slots")

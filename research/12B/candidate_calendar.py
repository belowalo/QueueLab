"""Build a calendar candidate from public schedule metadata and the 09C draft.

This module has no market archive or live access interface.
"""
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "research/09C/split_plan.json"
OUTPUT = ROOT / "private/runs/12B/candidate-calendar.json"
NS = 10**9
YEAR_START, YEAR_END = date(2017, 1, 1), date(2018, 1, 1)
ZONE = "Europe/Warsaw"
BASE_HOURS = (time(9), time(16, 50))
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SPRING = datetime(2017, 3, 26, 1, tzinfo=timezone.utc)
AUTUMN = datetime(2017, 10, 29, 1, tzinfo=timezone.utc)
WEEKDAY_CLOSURES = {
    "2017-01-06": "Epiphany",
    "2017-04-14": "Good Friday (candidate exchange closure)",
    "2017-04-17": "Easter Monday",
    "2017-05-01": "May Day",
    "2017-05-03": "Constitution Day",
    "2017-06-15": "Corpus Christi",
    "2017-08-15": "Assumption",
    "2017-11-01": "All Saints' Day",
    "2017-12-25": "Christmas Day",
    "2017-12-26": "Second day of Christmas",
}
REFERENCES = {
    "exchange_hours": "https://www.mbank.pl/pdf/inwestycje/gielda/szog_pl.pdf#page=27",
    "civil_holidays": "https://eli.gov.pl/api/acts/DU/2015/90/text.html",
    "closure_date_crosscheck": "https://marketcalendars.com/markets/gpw?year=2017",
    "annual_total_crosscheck": "https://nbp.pl/wp-content/uploads/2022/11/bankoteka-24-en.pdf#page=12",
    "standard_time": "https://eli.gov.pl/eli/DU/2004/144/ogl",
    "dst_transition_times": "https://eli.gov.pl/eli/DU/2016/1833/ogl",
}


def utc_ns(value):
    delta = value.astimezone(timezone.utc) - EPOCH
    return (delta.days * 86400 + delta.seconds) * NS + delta.microseconds * 1000


def statutory_offset_seconds(utc):
    return 7200 if SPRING <= utc < AUTUMN else 3600


def session_days():
    """Only weekday schedules minus the independently corroborated closure list."""
    count = (YEAR_END - YEAR_START).days
    for i in range(count):
        day = YEAR_START + timedelta(days=i)
        if day.weekday() < 5 and day.isoformat() not in WEEKDAY_CLOSURES:
            yield day


def build(plan, plan_digest, exceptions=None):
    """Generate calendar roles. Exceptions model scheduled short sessions in tests."""
    if plan["venue_timezone"] != ZONE or plan["production_access"] is not False:
        raise ValueError("candidate requires the access-disabled Warsaw plan")
    zone = ZoneInfo(ZONE)
    schedule = plan["schedule"]
    step = timedelta(seconds=schedule["step_seconds"])
    lookback = timedelta(seconds=schedule["lookback_seconds"])
    horizon = timedelta(seconds=schedule["horizon_seconds"])
    span = datetime.combine(YEAR_START, time.fromisoformat(schedule["end_local"])) - datetime.combine(
        YEAR_START, time.fromisoformat(schedule["start_local"]))
    if step <= timedelta(0) or span <= timedelta(0) or span % step:
        raise ValueError("decision window must divide into a positive integer number of steps")
    starts = span // step
    held_slots = [i for block in plan["primary_blocks"] if block["role"] == "holdout"
                  for i in range(block["first"], block["last"] + 1)]
    role_by_slot = {}
    previous_last = 0
    for block in plan["primary_blocks"]:
        if block["first"] != previous_last + 1 or block["last"] < block["first"]:
            raise ValueError("roles must cover contiguous disjoint ordinals")
        for slot in range(block["first"], block["last"] + 1):
            role_by_slot[slot] = block["role"]
        previous_last = block["last"]

    days = tuple(session_days())
    dev = tuple(date.fromisoformat(x) for x in plan["development_excluded"])
    if len(days) != 250 or tuple(days[:len(dev)]) != dev:
        raise ValueError("candidate year total or development anchor changed")
    exceptions = exceptions or {}
    if not set(exceptions).issubset(days):
        raise ValueError("a shortened session must occupy a scheduled date")
    rows = []
    for number, day in enumerate(days, 1):
        start = datetime.combine(day, time.fromisoformat(schedule["start_local"]), zone)
        end = start + (starts - 1) * step + horizon
        first = start - lookback
        open_local, close_local = exceptions.get(day, BASE_HOURS)
        opening = datetime.combine(day, open_local, zone)
        closing = datetime.combine(day, close_local, zone)
        times = [opening, first, start, start + (starts - 1) * step, end, closing]
        offset = statutory_offset_seconds(start.astimezone(timezone.utc))
        if any(t.utcoffset() != timedelta(seconds=offset) for t in times):
            raise ValueError("IANA timezone and statutory offset disagree within a candidate session")
        fits = opening <= first and end <= closing
        slot = number - len(dev)
        role = "development_excluded" if slot <= 0 else role_by_slot.get(slot, "outside_draft")
        rows.append({
            "session": day.isoformat(), "venue_ordinal": number,
            "draft_slot": slot if slot in role_by_slot else None,
            "draft_role": role, "transfer_parallel_slot": slot if slot in held_slots else None,
            "utc_offset_seconds": offset,
            "scheduled_open_utc_ns": utc_ns(opening), "scheduled_close_utc_ns": utc_ns(closing),
            "first_lookback_utc_ns": utc_ns(first), "first_start_utc_ns": utc_ns(start),
            "last_start_utc_ns": utc_ns(times[3]), "last_endpoint_utc_ns": utc_ns(end),
            "window_fits_candidate_schedule": fits, "explicit_short_session": day in exceptions,
            "actual_phase_or_feed_eligible": None,
        })
    study = [row for row in rows if row["draft_slot"] is not None]
    if len(study) != len(role_by_slot):
        raise ValueError("candidate calendar cannot fill the fixed slot map")
    if any(a["last_endpoint_utc_ns"] >= b["first_lookback_utc_ns"] for a, b in zip(study, study[1:])):
        raise ValueError("candidate cutoffs overlap across sessions")
    eligible = Counter(row["draft_role"] for row in study if row["window_fits_candidate_schedule"])
    eligible["transfer_holdout"] = eligible["holdout"]
    feasibility = {
        role: {"candidate_schedule_ceiling": eligible[role], "minimum_usable": minimum,
               "schedule_allows_minimum": eligible[role] >= minimum, "actual_usable_dates": None}
        for role, minimum in plan["minimum_dates"].items()
    }
    return {
        "schema_version": 1, "status": "METADATA_CANDIDATE_NOT_APPROVED", "production_access": False,
        "market": "GPW regulated Main Market equities", "venue_timezone": ZONE, "year": 2017,
        "hours_basis": "normal equity continuous-trading schedule; exception sweep incomplete",
        "date_basis": "weekday schedule, statutory holidays and candidate Good Friday closure",
        "utc_offset_transitions": [SPRING.isoformat(), AUTUMN.isoformat()],
        "weekday_closures": WEEKDAY_CLOSURES, "references": REFERENCES,
        "split_plan_sha256": plan_digest, "starts_per_candidate_session": starts,
        "side_keys_per_candidate_session": starts * len(schedule["sides"]),
        "step_ns": schedule["step_seconds"] * NS,
        "feasibility": feasibility, "sessions": rows,
    }


def main():
    raw = PLAN.read_bytes()
    output = build(json.loads(raw), sha256(raw).hexdigest())
    encoded = json.dumps(output, ensure_ascii=True, sort_keys=True, indent=2) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(encoded.encode("ascii"))
    print(f"{len(output['sessions'])} candidate sessions; SHA-256 {sha256(OUTPUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()


"""Metadata-only 2017 session count cross-check. See coordination/handoffs/13B.md."""
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "private/runs/12B/candidate-calendar.json"
OUTPUT = ROOT / "private/runs/13B/calendar-audit.json"
EXPECTED = "6894502a4a34204c46d0a626da1d70dbafd6008bd1b620523d6a9ce808b690a2"
TOTALS = [21, 20, 23, 18, 21, 21, 21, 22, 21, 22, 21, 19]
CLOSED = {"01-06", "04-14", "04-17", "05-01", "05-03", "06-15", "08-15",
          "11-01", "12-25", "12-26"}


def check(candidate):
    if candidate["production_access"] is not False:
        raise ValueError("live access disabled")
    days = [date.fromisoformat(row["session"]) for row in candidate["sessions"]]
    if sorted(set(days)) != days:
        raise ValueError("duplicate or misordered session")
    if any(day.year != 2017 or day.weekday() >= 5 for day in days):
        raise ValueError("outside the weekday calendar")
    weekdays = {date(2017, 1, 1) + timedelta(days=i) for i in range(365)
                if (date(2017, 1, 1) + timedelta(days=i)).weekday() < 5}
    missing = {day.strftime("%m-%d") for day in weekdays.difference(days)}
    counts = Counter(d.month for d in days)
    if [counts[i] for i in range(1, 13)] != TOTALS:
        raise ValueError("monthly session count disagrees with published totals")
    if missing != CLOSED:
        raise ValueError("same counts but different exception dates")
    if any(r["actual_phase_or_feed_eligible"] is not None for r in candidate["sessions"]):
        raise ValueError("actual eligibility cannot be inferred")
    return {"year": 2017, "weekday_count": len(weekdays), "session_count": len(days),
            "monthly_scheduled": TOTALS, "excluded_weekdays": sorted(missing),
            "exception_register_verified": False, "production_access": False,
            "candidate_sha256": EXPECTED,
            "source": "GPW monthly session-count notices, via reports linked in coordination/handoffs/13B.md. Schedule metadata only."}


if __name__ == "__main__":
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("12B candidate changed")
    result = check(json.loads(raw))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("ascii"))
    print(result["session_count"], "scheduled sessions. No feed eligibility decision.")

"""Generated fixtures only. Offline diagnostics for 13D draft, no production interface."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
from zoneinfo import ZoneInfo

NS = 10**9
STEP = 30 * NS
GAP = 180 * NS
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def utc_ns(day, wall):
    local = datetime.combine(day, wall, ZoneInfo("Europe/Warsaw"))
    delta = local.astimezone(timezone.utc) - EPOCH
    return (delta.days * 86400 + delta.seconds) * NS


@dataclass(frozen=True)
class State:
    """Synthetic post-message state. Each side is an immutable tuple of price/size levels."""
    ns: int
    bids: tuple = ((100, 10),)
    asks: tuple = ((110, 10),)
    reset: bool = False
    valid: bool = True


@dataclass(frozen=True)
class Fixture:
    day: date
    orders: tuple
    bounds: tuple | None
    off_phase: tuple = ()
    hours: tuple = (time(9), time(16, 50))
    phase_known: bool = False
    clock_verified: bool = True
    scheduled: bool = True


def sample(day=date(2032, 1, 12)):
    start = utc_ns(day, time(10))
    events = tuple(State(start + i * STEP) for i in range(-3, 602))
    return Fixture(day, events, (events[0].ns, events[-1].ns))


def gaps(times):
    if any(type(t) is not int for t in times):
        raise ValueError("integer nanoseconds required")
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("clock reversal")
    return tuple((a, b) for a, b in zip(times, times[1:]) if b-a > GAP)


def intersects(intervals, start, end):
    return any(left < end and start < right for left, right in intervals)


def ledger(fixture, lag_ns=0, strict_phase=False):
    """Return only audit metadata and synthetic labels. No feature or live-access path."""
    if type(lag_ns) is not int or not 0 <= lag_ns <= NS:
        raise ValueError("lag outside synthetic policy")
    if any(type(v) is not bool for v in (strict_phase, fixture.phase_known,
                                         fixture.clock_verified, fixture.scheduled)):
        raise ValueError("boolean policy flags required")
    if any(type(a) is not int or type(b) is not int or a >= b for a, b in fixture.off_phase):
        raise ValueError("bad phase interval")
    t0 = utc_ns(fixture.day, time(10))
    stop = utc_ns(fixture.day, time(15))
    assert stop - t0 == 600 * STEP
    events = fixture.orders
    times = tuple(x.ns for x in events)
    silences = gaps(times)
    resets = [x.ns for x in events if x.reset]
    day_issues = []
    if not fixture.scheduled or fixture.day.weekday() >= 5:
        day_issues.append("unscheduled")
    if not fixture.clock_verified:
        day_issues.append("unverified_clock")
    if not fixture.phase_known and strict_phase:
        day_issues.append("unknown_phase")
    if utc_ns(fixture.day, fixture.hours[0]) > t0 - STEP or utc_ns(fixture.day, fixture.hours[1]) < stop:
        day_issues.append("short_session")
    if fixture.bounds is None:
        day_issues.append("missing_bounds")
    else:
        left, right = fixture.bounds
        if type(left) is not int or type(right) is not int or left >= right:
            raise ValueError("bad coverage bounds")
        if left > t0 - STEP or right < stop:
            day_issues.append("insufficient_bounds")
        if times and (times[0] < left or times[-1] > right):
            raise ValueError("events outside declared bounds")
    if not times or times[0] >= t0 - STEP or times[-1] < stop:
        day_issues.append("missing_bracket")
    midnight = utc_ns(fixture.day, time())
    tomorrow = utc_ns(fixture.day + timedelta(days=1), time())
    if times and (times[0] < midnight or times[-1] >= tomorrow):
        raise ValueError("cross-session events")
    for event in events:
        if type(event.valid) is not bool or type(event.reset) is not bool:
            raise ValueError("malformed state")
        for levels in (event.bids, event.asks):
            if len(dict(levels)) != len(levels) or any(
                type(v) is not int or v <= 0 for pair in levels for v in pair
            ):
                raise ValueError("invalid displayed level")

    def prefix(cutoff):
        index = bisect_left(times, cutoff)
        return events[index - 1] if index else None

    def audit(start, end, required):
        issues = list(day_issues)
        if fixture.bounds and start < fixture.bounds[0]:
            issues.append("insufficient_lookback")
        if intersects(silences, start, end):
            issues.append("silence")
        if intersects(fixture.off_phase, start, end):
            issues.append("off_phase")
        if bisect_left(resets, start) != bisect_left(resets, end):
            issues.append("epoch_break")
        for name, state in required:
            if state is None:
                issues.append(name + "_missing")
            elif not state.valid or state.reset:
                issues.append(name + "_invalid")
            elif state.bids and state.asks and max(dict(state.bids)) >= min(dict(state.asks)):
                issues.append(name + "_crossed")
        return issues

    for t in range(t0, stop, STEP):
        origin, end = prefix(t), prefix(t + STEP)
        history = prefix(t - STEP)
        clean = audit(t - STEP, t + STEP, (("history", history), ("start", origin), ("end", end)))
        source = prefix(t - lag_ns)
        shifted = audit(t - lag_ns - STEP, t - lag_ns,
                        (("history", prefix(t - lag_ns - STEP)), ("source", source)))
        for side in ("bids", "asks"):
            reasons, degraded = clean.copy(), shifted.copy()
            if origin and not getattr(origin, side):
                reasons.append("empty_start")
            if source and not getattr(source, side):
                degraded.append("empty_source")
            loss = better = None
            if not reasons:
                best = max if side == "bids" else min
                book = dict(getattr(origin, side))
                price = best(book)
                final = dict(getattr(end, side))
                loss = int(2 * final.get(price, 0) <= book[price])
                better = bool(final) and best([price, *final]) != price
            yield {"session": fixture.day.isoformat(), "t_ns": t, "side": side[:-1],
                   "clean_reasons": reasons, "input_reasons": degraded,
                   "loss": loss, "better": better, "paired": not (reasons or degraded),
                   "phase_unverified": not fixture.phase_known,
                   "source_age_ns": None if source is None else t - source.ns}


def summarize(rows, day):
    data = list(rows)
    t0 = utc_ns(day, time(10))
    expected = {(day.isoformat(), t0 + i*STEP, side) for i in range(600) for side in ("bid", "ask")}
    keys = {(r["session"], r["t_ns"], r["side"]) for r in data}
    if keys != expected or len(data) != len(keys):
        raise ValueError("schedule ledger mismatch")
    for row in data:
        expected_pair = not (row["clean_reasons"] or row["input_reasons"])
        if row["paired"] is not expected_pair:
            raise ValueError("inconsistent pair availability")
        if row["clean_reasons"]:
            if row["loss"] is not None or row["better"] is not None:
                raise ValueError("invalid endpoint must remain unknown")
        elif type(row["loss"]) is not int or row["loss"] not in (0, 1) or type(row["better"]) is not bool:
            raise ValueError("invalid known label")
    known = sum(r["paired"] for r in data)
    return {"production_access": False, "synthetic": True, "scheduled": len(data),
            "paired": known, "draft_floor_met": known >= 1080,
            "unknown_phase_keys": sum(r["phase_unverified"] for r in data),
            "clean_reasons": dict(Counter(reason for r in data for reason in r["clean_reasons"])),
            "input_reasons": dict(Counter(reason for r in data for reason in r["input_reasons"]))}


if __name__ == "__main__":
    from dataclasses import replace
    fixture = sample()
    t0 = utc_ns(fixture.day, time(10))
    variants = {
        "scheduled": fixture,
        "require_confirmed": replace(fixture, phase_known=False),
        "gap": replace(fixture, orders=fixture.orders[:5] + fixture.orders[11:]),
        "auction": replace(fixture, off_phase=((t0, t0 + STEP),)),
        "reset": replace(fixture, orders=fixture.orders[:4] + (State(t0 + STEP, reset=True),)
                         + fixture.orders[5:]),
    }
    print(json.dumps({name: summarize(ledger(item, strict_phase=name=="require_confirmed"), item.day)
                      for name, item in variants.items()}, sort_keys=True, indent=2))

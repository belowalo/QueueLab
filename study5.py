"""Study 5: synthetic source coverage before transfer learning.

Run python -B study5.py. No files, network, model fitting or target observations.
Each fictional session has one reported bid level and one reported ask level.
An independent order ledger checks those reports at each completed time step.
The experiment isolates aggregate consistency. All other eligibility checks are
assumed satisfied, so passing this demonstration only permits the next review.
"""

from dataclasses import dataclass
from typing import NamedTuple

SOURCES = ("Ash", "Birch", "Cedar", "Elm")
SLOTS = tuple(range(1, 49))
STEPS = 600
SIDES = ("bid", "ask")
MIN_KEYS = 1080
MIN_DATES = 44


class Event(NamedTuple):
    action: str
    order: str
    side: str
    price: int
    quantity: int
    reported_quantity: int
    reported_count: int


class Ledger:
    """A report can invalidate a level but cannot remove an order."""

    def __init__(self):
        self.live = {}
        self.unresolved = set()

    def finish_step(self, events):
        """Apply one timestamp in feed order, using the last report per level."""
        reports = {}
        for event in events:
            level = event.side, event.price
            if event.side not in SIDES or event.price <= 0 or not event.order:
                raise ValueError("invalid order identity or level")
            if min(event.reported_count, event.reported_quantity) < 0:
                raise ValueError("negative report")
            if event.action == "add":
                if event.order in self.live or event.quantity <= 0:
                    raise ValueError("duplicate or empty add")
                self.live[event.order] = (level, event.quantity)
            elif event.action == "delete":
                if event.order not in self.live or self.live[event.order][0] != level:
                    raise ValueError("unknown order or wrong level")
                del self.live[event.order]
            else:
                raise ValueError("unsupported action")
            reports[level] = event.reported_quantity, event.reported_count

        for level, report in reports.items():
            sizes = [q for address, q in self.live.values() if address == level]
            if (sum(sizes), len(sizes)) == report:
                self.unresolved.discard(level)
            else:
                self.unresolved.add(level)
        return not self.unresolved


def tape(stock, slot, conflict_steps, *, control=False):
    """Generate a complete session. The control keeps the same deletion time and correct totals."""
    if type(conflict_steps) is not int or stock not in SOURCES or slot not in SLOTS or not 0 <= conflict_steps < STEPS - 1:
        raise ValueError("outside the synthetic schedule")
    price = 500 + 10 * SOURCES.index(stock) + slot
    size = 3 + slot % 7
    yield [Event("add", "a", "ask", price + 1, 9, 9, 1),
           Event("add", "b", "bid", price, size, size, 1)]
    report = (6, 1) if conflict_steps and not control else (size + 6, 2)
    yield [Event("add", "c", "bid", price, 6, *report)]
    for step in range(2, STEPS):
        if step == 1 + max(conflict_steps, 1):
            yield [Event("delete", "b", "bid", price, size, 6, 1)]
        else:
            yield []


def coverage(events):
    book = Ledger()
    clean = set()
    for step, group in enumerate(events):
        if step >= STEPS:
            raise ValueError("excess steps")
        if book.finish_step(group):
            clean.update((step, side) for side in SIDES)
    return clean


@dataclass(frozen=True)
class Support:
    per_source: dict
    common: tuple
    excluded: dict

    @property
    def eligible(self):
        return len(self.common) >= MIN_DATES


def investigate(conflicts, *, control=False):
    """A missing session contributes no keys and keeps its original slot."""
    schedule = {(s, d) for s in SOURCES for d in SLOTS}
    if not conflicts.keys() <= schedule:
        raise ValueError("unknown source or date")
    counts = dict.fromkeys(SOURCES, 0)
    common = []
    excluded = {}
    for day in SLOTS:
        failures = {}
        for stock in SOURCES:
            duration = conflicts.get((stock, day), 0)
            if duration is None:
                failures[stock] = "missing"
                continue
            n = len(coverage(tape(stock, day, duration, control=control)))
            if n >= MIN_KEYS:
                counts[stock] += 1
            else:
                failures[stock] = f"{n} clean keys"
        if failures:
            excluded[day] = failures
        else:
            common.append(day)
    return Support(counts, tuple(common), excluded)


# Nonoverlapping losses expose why checking the smallest source count fails.
FAILURES = {("Ash", 4): 70, ("Birch", 8): 70, ("Cedar", 12): 70,
            ("Elm", 16): 70, ("Ash", 20): 70}


def main():
    print("Study 5 | Synthetic training coverage only")
    print(f"Minimum {MIN_KEYS} of {STEPS * len(SIDES)} keys per source and date, "
          f"{MIN_DATES} shared dates out of {len(SLOTS)}.")
    for label, control in [("Control", True), ("Conflicting reports", False)]:
        result = investigate(FAILURES, control=control)
        print(f"\n{label}")
        print("Eligible dates: " + ", ".join(f"{s} {n}" for s, n in result.per_source.items()))
        for day, reasons in result.excluded.items():
            for stock, reason in reasons.items():
                print(f"  Slot {day:02d}  {stock}: {reason}")
        print(f"Common dates: {len(result.common)}  {'PASS' if result.eligible else 'FAIL'}")
    print("\nA second bid reports only its own size while the earlier bid is live.")
    print("Both sides stay excluded until the book reconciles. No transfer test ran.")


if __name__ == "__main__":
    main()

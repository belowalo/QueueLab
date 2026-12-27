"""Replay the six PEKAO development sessions from WSELOB-2017.

Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Transformation: replay order lifecycle and independently reconstruct visible depth.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from itertools import groupby
from operator import index
from pathlib import Path
import sys


DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
_ROOT = Path(__file__).resolve().parents[3] / "private" / "runs" / "07"
_SOURCE = "PEKAO_lob_2017_zlib.h5"
_SECOND = 1_000_000_000
_FIELDS = (
    "index", "time", "priority_date", "order_date", "symbol_idx", "price",
    "agg_volume", "volume", "order_id", "num_orders", "side", "order_type",
    "action_type", "price_level",
)
Level = tuple[int, int]
OrderKey = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _Order:
    level: Level
    quantity: int
    opened_ns: int | None


def _level(side: int, raw_price: int, decimals: int) -> Level:
    if side not in (1, 2, 5) or raw_price < 0 or not 0 <= decimals <= 18:
        raise ValueError("invalid_level")
    if decimals <= 4:
        price = raw_price * 10 ** (4 - decimals)
    else:
        price, remainder = divmod(raw_price, 10 ** (decimals - 4))
        if remainder:
            raise ValueError("invalid_level")
    return (2 if side == 5 else side, price)


class _Replay:
    def __init__(self, age_start_ns: int):
        self.age_start_ns = age_start_ns
        self.epoch = 0
        self.last_event_ns = None
        self.initializing = True
        self.orders: dict[OrderKey, _Order] = {}
        self.levels: dict[Level, dict[OrderKey, _Order]] = {}
        self.quantities: Counter[Level] = Counter()
        self.aggregate_uncertainty: dict[Level, int] = {}
        self.lifecycle_uncertainty: set[Level] = set()
        self.feed_issue: str | None = None
        self.stats: Counter[str] = Counter()
        self.longest_recovery_ns = 0

    def _reset(self):
        self.epoch += 1
        self.initializing = True
        self.orders.clear()
        self.levels.clear()
        self.quantities.clear()
        self.aggregate_uncertainty.clear()
        self.lifecycle_uncertainty.clear()
        self.feed_issue = None
        self.stats["resets"] += 1

    def _remove(self, key: OrderKey) -> _Order | None:
        order = self.orders.pop(key, None)
        if order is not None and order.level[1] > 0:
            bucket = self.levels[order.level]
            del bucket[key]
            self.quantities[order.level] -= order.quantity
            if not bucket:
                del self.levels[order.level]
                del self.quantities[order.level]
        return order

    def _insert(self, key: OrderKey, order: _Order):
        self.orders[key] = order
        if order.level[1] > 0:
            self.levels.setdefault(order.level, {})[key] = order
            self.quantities[order.level] += order.quantity

    def _flag_lifecycle(self, *levels: Level):
        self.stats["lifecycle_anomalies"] += 1
        self.lifecycle_uncertainty.update(level for level in levels if level[1] > 0)

    def _totals(self, level: Level) -> tuple[int, int]:
        return self.quantities[level], len(self.levels.get(level, ()))

    def apply_group(self, time: int, rows):
        """Apply a timestamp atomically and inspect its final report per level."""
        if self.last_event_ns is not None and time <= self.last_event_ns:
            raise ValueError("order messages must be grouped in increasing timestamp order")
        self.last_event_ns = time
        reports: dict[Level, tuple[int, int]] = {}
        for row in rows:
            self.stats["rows"] += 1
            _, _, _, date, symbol, price, total, quantity, oid, count, side, _, action, scale = row
            if action == b"F":
                self._reset()
                reports.clear()
                continue
            if action not in (b"A", b"M", b"D", b"Y"):
                self.feed_issue = "unsupported_action"
                self.stats[self.feed_issue] += 1
                continue
            if action != b"Y":
                self.initializing = False
            try:
                level = _level(side, price, scale)
            except ValueError:
                self.feed_issue = "invalid_level"
                self.stats[self.feed_issue] += 1
                continue

            key = (symbol, date, oid)
            old = self._remove(key)
            if (old is None and action in (b"M", b"D")) or (
                old is not None and action in (b"A", b"Y")
            ):
                self._flag_lifecycle(level, *(() if old is None else (old.level,)))
            if old is not None and action == b"D" and old.level != level:
                self._flag_lifecycle(level, old.level)

            if action != b"D":
                if quantity <= 0:
                    self._flag_lifecycle(level)
                    self.stats["nonpositive_quantity"] += 1
                else:
                    opened = None
                    if action == b"A" and time >= self.age_start_ns:
                        opened = time
                    if action == b"M" and old is not None:
                        opened = old.opened_ns
                        if old.level != level or quantity > old.quantity:
                            opened = time if time >= self.age_start_ns else None
                    self._insert(key, _Order(level, quantity, opened))
            if level[1] == 0:
                self.stats["non_displayed_rows"] += 1
                continue

            report = (total, count)
            reports[level] = report
            computed_quantity, computed_count = self._totals(level)
            self.stats["row_quantity_mismatch"] += computed_quantity != total
            self.stats["row_count_mismatch"] += computed_count != count

        for level, report in reports.items():
            if self._totals(level) != report:
                self.stats["end_of_group_mismatch"] += 1
                self.aggregate_uncertainty.setdefault(level, time)
                continue
            opened = self.aggregate_uncertainty.pop(level, None)
            if opened is not None:
                self.stats["aggregate_recoveries"] += 1
                self.longest_recovery_ns = max(self.longest_recovery_ns, time - opened)
            if report == (0, 0):
                self.lifecycle_uncertainty.discard(level)

    def snapshot(self, time: int) -> dict:
        sides: dict[int, dict] = {1: {}, 2: {}}
        for (side, price), orders in sorted(self.levels.items()):
            values = [(order.quantity, order.opened_ns) for order in orders.values()]
            sides[side][price] = tuple(sorted(values, key=lambda pair: (
                pair[0], -1 if pair[1] is None else pair[1],
            )))
        bids, asks = sides[1], sides[2]
        reason = self.feed_issue
        if reason is None:
            if self.last_event_ns is None:
                reason = "no_observed_events"
            elif self.initializing:
                reason = "initializing"
            elif self.lifecycle_uncertainty:
                reason = "unresolved_lifecycle"
            elif self.aggregate_uncertainty:
                reason = "unresolved_reported_level"
            elif bids and asks and max(bids) >= min(asks):
                reason = "locked_or_crossed"
        return {
            "t_ns": time,
            "epoch": self.epoch,
            "valid": reason is None,
            "reason": reason,
            "last_event_ns": self.last_event_ns,
            "bids": bids,
            "asks": asks,
        }


def _iter_snapshots(rows, times_ns, replay: _Replay):
    groups = groupby(rows, key=lambda row: row[1])
    pending = next(groups, None)
    last_request = None
    for requested in times_ns:
        if isinstance(requested, bool):
            raise TypeError("snapshot timestamps must be integers")
        time = index(requested)
        if last_request is not None and time < last_request:
            raise ValueError("snapshot timestamps must be nondecreasing")
        last_request = time
        while pending is not None and pending[0] < time:
            replay.apply_group(*pending)
            pending = next(groups, None)
        yield replay.snapshot(time)


def _h5py():
    dependency = str(_ROOT / "deps")
    # Keep the dependency directory scoped to importing the locally installed package.
    sys.path.insert(0, dependency)
    try:
        return import_module("h5py")
    finally:
        sys.path.remove(dependency)


def _read_day(day: str):
    if day not in DAYS:
        raise ValueError(f"unsupported PEKAO day: {day!r}")
    with _h5py().File(_ROOT / _SOURCE, "r") as source:
        table = source[f"d{day}"]["table"]
        if table.dtype.names != _FIELDS:
            raise ValueError("unexpected PEKAO order schema")
        return table[:].tolist()


def _age_start(day: str) -> int:
    date = datetime.strptime(day, "%Y%m%d").replace(hour=8, tzinfo=timezone.utc)
    return int(date.timestamp()) * _SECOND


def snapshots(day: str, times_ns):
    """Yield detached snapshots from strict UTC-nanosecond prefixes.

    Read-only, six-session PEKAO adapter. The validity flag covers observable
    book consistency. See research/07B/API.md for coverage and phase limits.
    """
    rows = _read_day(day)
    yield from _iter_snapshots(rows, times_ns, _Replay(_age_start(day)))


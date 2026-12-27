"""Sequence-first Coinbase replay. Feature rows are frozen before applying each open."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from heapq import heappop, heappush
from math import log1p, sqrt

SECOND = 1_000_000
END = 180 * SECOND
HORIZON = 5 * SECOND
LAG = 100_000
ZERO = Decimal(0)

DOMAIN = ("distance", "level_size", "own_size", "buy")
BOOK = ("distance", "level_size", "own_size", "buy", "spread",
        "same_touch_size", "opposite_touch_size")
FLOW = ("same_trade_count", "opposite_trade_count", "same_trade_size", "opposite_trade_size")
ORDER = ("level_count", "size_cv", "known_age_fraction", "mean_known_age",
         "snapshot_age_present", "no_known_age")
COMMON = BOOK + FLOW


def log_size(size):
    return log1p(float(size) * 1000)


def elapsed(value, midnight):
    delta = datetime.fromisoformat(value) - midnight
    return (delta.days * 86_400 + delta.seconds) * SECOND + delta.microseconds


class Aggregate:
    def __init__(self):
        self.depth = {}
        self.heaps = {"buy": [], "sell": []}
        self.queued = set()

    def add(self, level, delta):
        qty = self.depth.get(level, ZERO) + delta
        if qty:
            if level not in self.queued:
                side, price = level
                heappush(self.heaps[side], -price if side == "buy" else price)
                self.queued.add(level)
            self.depth[level] = qty
        else:
            self.depth.pop(level, None)

    def touch(self, side):
        heap = self.heaps[side]
        while heap:
            price = -heap[0] if side == "buy" else heap[0]
            level = side, price
            if level in self.depth:
                return price
            heappop(heap)
            self.queued.remove(level)
        return None

    def features(self, level, own):
        side, price = level
        other = "sell" if side == "buy" else "buy"
        same, opposite = self.touch(side), self.touch(other)
        if same is None or opposite is None:
            return None
        offset = (same - price if side == "buy" else price - same)
        distance = float(10_000 * offset / same)
        signed_log_distance = log1p(abs(distance)) if distance >= 0 else -log1p(-distance)
        spread = abs(opposite - same) * 20_000 / (opposite + same)
        return (signed_log_distance, log_size(self.depth.get(level, ZERO)),
                log_size(own), int(side == "buy"), log1p(float(spread)),
                log_size(self.depth[side, same]), log_size(self.depth[other, opposite]))


@dataclass
class Resting:
    level: tuple
    size: Decimal
    opened: int | None


@dataclass(frozen=True)
class OpenFeatures:
    sequence: int
    time: int
    common: tuple | None
    order: tuple | None
    stale: tuple | None


class Replay:
    def __init__(self, day):
        self.midnight = datetime.fromisoformat(day + "T00:00:00+00:00")
        self.sequence = self.snapshot_sequence = None
        self.clock = None
        self.first_time = None
        self.coverage = None
        self.book, self.stale = Aggregate(), Aggregate()
        self.active = {}
        self.members = defaultdict(dict)
        self.pending = deque()
        self.trades = deque()
        self.trade_count = Counter()
        self.trade_size = Counter()
        self.counts = Counter()
        self.opens = {}
        self.first_match = {}
        self.first_change = {}
        self.done = {}
        self.suspect = set()

    def update(self, oid, old, new, time):
        changes = []
        if old and new and old.level == new.level:
            changes.append((old.level, new.size - old.size))
        else:
            if old:
                changes.append((old.level, -old.size))
            if new:
                changes.append((new.level, new.size))
        if old:
            del self.members[old.level][oid]
            if not self.members[old.level]:
                del self.members[old.level]
        if new:
            self.active[oid] = self.members[new.level][oid] = new
        else:
            del self.active[oid]
        for level, delta in changes:
            if delta:
                self.book.add(level, delta)
                if time is None:
                    self.stale.add(level, delta)
                else:
                    self.pending.append((time, level, delta))

    def advance_features(self, time):
        while self.pending and self.pending[0][0] < time - LAG:
            _, level, delta = self.pending.popleft()
            self.stale.add(level, delta)
        while self.trades and self.trades[0][0] < time - SECOND:
            _, side, size = self.trades.popleft()
            self.trade_count[side] -= 1
            self.trade_size[side] -= size

    def order_features(self, level, time):
        sizes = []
        ages = []
        for resting in self.members.get(level, {}).values():
            if resting.size:
                sizes.append(float(resting.size))
                if resting.opened is not None:
                    ages.append(time - resting.opened)
        n, known = len(sizes), len(ages)
        mean = sum(sizes) / n if n else 0
        cv = sqrt(sum((size - mean) ** 2 for size in sizes) / n) / mean if n else 0
        return (log1p(n), log1p(cv), known / n if n else 0,
                log1p(sum(ages) / (known * SECOND)) if known else 0,
                int(known < n), int(not known))

    def features(self, level, own, time):
        self.advance_features(time)
        side = level[0]
        other = "sell" if side == "buy" else "buy"
        flow = (log1p(self.trade_count[side]), log1p(self.trade_count[other]),
                log_size(self.trade_size[side]), log_size(self.trade_size[other]))
        common = self.book.features(level, own)
        stale = self.stale.features(level, own)
        return OpenFeatures(self.sequence, time, common + flow if common else None,
                            self.order_features(level, time), stale + flow if stale else None)

    def process(self, event):
        kind = event["type"]
        sequence = event["sequence"]
        if event.get("product_id", "BTC-USD") != "BTC-USD":
            raise ValueError("unexpected product")
        if kind == "full_snapshot":
            if self.sequence is not None:
                raise ValueError("unexpected second snapshot")
            self.sequence = self.snapshot_sequence = sequence
            for key, side in (("bids", "buy"), ("asks", "sell")):
                for price, size, oid in event[key]:
                    if oid in self.active or Decimal(size) <= 0:
                        raise ValueError("invalid snapshot order")
                    self.update(oid, None, Resting((side, Decimal(price)), Decimal(size), None), None)
            self.counts["snapshot_orders"] = len(self.active)
            return
        if self.sequence is None:
            self.counts["pre_snapshot_messages"] += 1
            return
        if sequence <= self.snapshot_sequence and self.sequence == self.snapshot_sequence:
            self.counts["at_or_before_snapshot_sequence"] += 1
            return
        if sequence != self.sequence + 1:
            raise ValueError(f"noncontiguous sequence after {self.sequence}: {sequence}")
        self.sequence = sequence

        raw_time = elapsed(event["time"], self.midnight)
        if self.clock is not None and raw_time < self.clock:
            self.counts["exchange_clock_regressions"] += 1
            self.counts["maximum_clock_regression_us"] = max(
                self.counts["maximum_clock_regression_us"], self.clock - raw_time)
        time = raw_time if self.clock is None else max(self.clock, raw_time)
        if self.first_time is None:
            self.first_time = time
        self.clock = time
        if time < END:
            self.coverage = time
        self.counts[kind] += 1
        oid = event.get("order_id")
        old = self.active.get(oid)
        if kind == "open":
            if old or oid in self.opens:
                raise ValueError("duplicate resting open")
            level = event["side"], Decimal(event["price"])
            own = Decimal(event["remaining_size"])
            if own <= 0:
                raise ValueError("nonpositive open size")
            self.opens[oid] = self.features(level, own, time)
            self.update(oid, None, Resting(level, own, time), time)
        elif kind == "match":
            maker = event["maker_order_id"]
            resting = self.active.get(maker)
            quantity = Decimal(event["size"])
            level = event["side"], Decimal(event["price"])
            if resting is None or quantity <= 0 or resting.level != level:
                raise ValueError("unreconciled maker reference, size or location")
            remaining = resting.size - quantity
            if remaining < 0:
                self.suspect.add(maker)
                self.counts["maker_overdraw"] += 1
            self.first_match.setdefault(maker, (time, sequence))
            taker = event["taker_order_id"]
            if maker == taker:
                raise ValueError("maker and taker IDs coincide")
            self.update(maker, resting, Resting(level, max(ZERO, remaining), resting.opened), time)
            if taker in self.active:
                # The role switch is observed, but its trigger may be missing.
                self.counts["resting_id_as_taker"] += 1
                self.suspect.add(taker)
                old_taker = self.active[taker]
                if quantity > old_taker.size:
                    self.counts["taker_overdraw"] += 1
                self.update(taker, old_taker, Resting(old_taker.level,
                            max(ZERO, old_taker.size - quantity), old_taker.opened), time)
            self.trades.append((time, level[0], quantity))
            self.trade_count[level[0]] += 1
            self.trade_size[level[0]] += quantity
        elif kind == "done" and old:
            reason = event["reason"]
            if (old.size != Decimal(event["remaining_size"]) or
                    (reason == "filled" and old.size != 0) or reason not in {"filled", "canceled"} or
                    old.level != (event["side"], Decimal(event["price"]))):
                self.suspect.add(oid)
                self.counts["done_mismatch"] += 1
            self.update(oid, old, None, time)
            self.done[oid] = (time, sequence, reason)
        elif kind == "change" and old:
            old_price = event.get("old_price", event.get("price"))
            if old.size != Decimal(event["old_size"]) or (old_price is not None and
                                                          old.level[1] != Decimal(old_price)):
                self.suspect.add(oid)
                self.counts["change_mismatch"] += 1
            new_price = event.get("new_price", event.get("price"))
            level = old.level if new_price is None else (old.level[0], Decimal(new_price))
            quantity = Decimal(event["new_size"])
            if quantity < 0:
                raise ValueError("negative change size")
            self.counts["active_changes"] += 1
            self.counts["active_price_changes"] += int(level != old.level)
            self.first_change.setdefault(oid, time)
            self.update(oid, old, Resting(level, quantity, old.opened), time)
        elif kind in {"done", "change"}:
            self.counts["nonresting_" + kind] += 1
            if oid in self.opens:
                self.suspect.add(oid)
                self.counts["event_after_done"] += 1
        elif kind != "received":
            raise ValueError(f"unexpected event type: {kind}")

    def cohort(self):
        if self.snapshot_sequence is None or self.coverage is None:
            raise ValueError("missing snapshot or sequenced coverage")
        self.counts["post_snapshot_opens"] = len(self.opens)
        self.counts["suspect_ids"] = len(self.suspect)
        self.counts["suspect_new_ids"] = len(self.suspect & self.opens.keys())
        for oid, row in self.opens.items():
            end = row.time + HORIZON
            if row.time < 0 or row.time >= END:
                self.counts["excluded_outside"] += 1
            elif oid in self.suspect:
                self.counts["excluded_unresolved"] += 1
            elif end > self.coverage:
                self.counts["excluded_followup"] += 1
            elif row.time < max(0, self.first_time) + SECOND:
                self.counts["excluded_warmup"] += 1
            elif row.common is None or row.stale is None:
                self.counts["excluded_touch"] += 1
            else:
                match = self.first_match.get(oid)
                done = self.done.get(oid)
                has_match = bool(match and match[0] <= end and (not done or match < done[:2]))
                has_cancel = bool(done and done[0] <= end and done[2] == "canceled")
                self.counts["eligible"] += 1
                self.counts["match_first"] += has_match
                self.counts["cancel_first"] += has_cancel and not has_match
                self.counts["cancel_after_match"] += has_cancel and has_match
                self.counts["neither"] += not has_match and not has_cancel
                self.counts["filled_done"] += bool(done and done[0] <= end and done[2] == "filled")
                self.counts["changed_within_horizon"] += self.first_change.get(oid, END) <= end
                yield row, int(has_match)



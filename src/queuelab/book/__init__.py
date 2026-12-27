"""Single-partition L2 reconstruction and causal decision sampling."""

from bisect import bisect_left
from datetime import date
from hashlib import sha256
from itertools import groupby
import json


__all__ = ["BookState", "decisions", "iter_books"]

SECOND = 1_000_000
DAY = 86_400 * SECOND
STALE_US = 2 * SECOND
WARMUP_US = 30 * SECOND
SIZE = {"BTCUSDT": 100_000, "ETHUSDT": 2_000_000}
UNIX_DAY = date(1970, 1, 1)


def _midnight(day):
    parsed = date.fromisoformat(day)
    if parsed.isoformat() != day:
        raise ValueError("day must use YYYY-MM-DD")
    return (parsed - UNIX_DAY).days * DAY


def _int64(value):
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


class _Depth:
    def __init__(self):
        self.quantities = {}
        self.prices = []

    def set(self, price, qty):
        known = price in self.quantities
        if qty:
            self.quantities[price] = qty
            if not known:
                self.prices.insert(bisect_left(self.prices, price), price)
        elif known:
            del self.quantities[price]
            del self.prices[bisect_left(self.prices, price)]
        return not qty and not known

    def top(self, bid):
        prices = self.prices[:-11:-1] if bid else self.prices[:10]
        return tuple((price, self.quantities[price]) for price in prices)

    def levels(self):
        return [[price, self.quantities[price]] for price in self.prices]


def _checkpoint_bytes(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")


class BookState:
    """State for one symbol and UTC day, checkpointable between batches."""

    def __init__(self):
        self.symbol = self.day = self._start = None
        self.batch = self.epoch = self.row_last = 0
        self.local_us = None
        self.unknown_deletes = 0
        self._in_snapshot = False
        self._awaiting_snapshot = True
        self._snapshot_incomplete = False
        self._depth = {"bid": _Depth(), "ask": _Depth()}

    def checkpoint(self):
        """Return a detached, JSON-serializable state and its SHA-256."""
        payload = {
            "version": 1,
            "symbol": self.symbol,
            "day": self.day,
            "batch": self.batch,
            "epoch": self.epoch,
            "row_last": self.row_last,
            "local_us": self.local_us,
            "unknown_deletes": self.unknown_deletes,
            "in_snapshot": self._in_snapshot,
            "awaiting_snapshot": self._awaiting_snapshot,
            "snapshot_incomplete": self._snapshot_incomplete,
            "depth": {side: depth.levels() for side, depth in self._depth.items()},
        }
        return {"payload": payload, "sha256": sha256(_checkpoint_bytes(payload)).hexdigest()}

    @classmethod
    def restore(cls, checkpoint):
        """Restore a checkpoint produced by this codec, verifying the full-state digest."""
        payload = checkpoint["payload"]
        if sha256(_checkpoint_bytes(payload)).hexdigest() != checkpoint["sha256"]:
            raise ValueError("book checkpoint digest mismatch")
        if payload["version"] != 1:
            raise ValueError("unsupported book checkpoint version")
        state = cls()
        for name in ("symbol", "day", "batch", "epoch", "row_last", "local_us", "unknown_deletes"):
            setattr(state, name, payload[name])
        if state.day is not None:
            state._start = _midnight(state.day)
        state._in_snapshot = payload["in_snapshot"]
        state._awaiting_snapshot = payload["awaiting_snapshot"]
        state._snapshot_incomplete = payload["snapshot_incomplete"]
        for side, depth in state._depth.items():
            for price, qty in payload["depth"][side]:
                depth.set(price, qty)
        return state

    def _apply(self, local_us, rows):
        if not _int64(local_us) or (self.local_us is not None and local_us <= self.local_us):
            raise ValueError(f"invalid or non-increasing depth batch local_us {local_us!r}")

        self.batch += 1
        row_first = None
        exchange_min = exchange_max = None
        changes = []
        malformed = False
        for row in rows:
            if self.symbol is None:
                self.symbol, self.day = row["symbol"], row["day"]
                if self.symbol not in SIZE:
                    raise ValueError(f"unsupported symbol {self.symbol!r}")
                self._start = _midnight(self.day)
            if (row["symbol"], row["day"]) != (self.symbol, self.day):
                raise ValueError("depth input must contain a single symbol and UTC day")
            if not self._start <= local_us < self._start + DAY:
                raise ValueError("depth local_us outside its UTC day")
            ordinal, exchange_us = row["row"], row["exchange_us"]
            if not _int64(ordinal) or ordinal <= self.row_last:
                raise ValueError(f"invalid or non-increasing depth row ordinal {ordinal!r}")
            if not _int64(exchange_us):
                raise ValueError(f"invalid exchange_us at row {ordinal}")
            if row_first is None:
                row_first = ordinal
                exchange_min = exchange_max = exchange_us
            else:
                exchange_min = min(exchange_min, exchange_us)
                exchange_max = max(exchange_max, exchange_us)
            self.row_last = ordinal

            snapshot, side, price, qty = (row.get(k) for k in ("snapshot", "side", "px", "qty"))
            if type(snapshot) is not bool:
                malformed = True
                continue
            if snapshot and not self._in_snapshot:
                # Consumers clear on an epoch change, so only edits following
                # the final clear can contribute to this batch's new epoch.
                changes.clear()
                self.epoch += 1
                self._depth = {"bid": _Depth(), "ask": _Depth()}
                self._awaiting_snapshot = False
                self._snapshot_incomplete = True
            self._in_snapshot = snapshot
            if not snapshot and self._snapshot_incomplete:
                if not self._depth["bid"].prices or not self._depth["ask"].prices:
                    self._awaiting_snapshot = True
                self._snapshot_incomplete = False
            if side not in ("bid", "ask") or not _int64(price) or price <= 0 or not _int64(qty) or qty < 0:
                malformed = True
                continue
            changes.append((side, price, qty))
            if not self._awaiting_snapshot:
                self.unknown_deletes += self._depth[side].set(price, qty)

        self.local_us = local_us
        bids = self._depth["bid"].top(bid=True)
        asks = self._depth["ask"].top(bid=False)
        if malformed:
            reason = "corrupt_change"
        elif self._awaiting_snapshot:
            reason = "awaiting_snapshot"
        elif not bids or not asks:
            reason = "empty_side"
        elif bids[0][0] >= asks[0][0]:
            reason = "crossed_touch"
        else:
            reason = ""
            self._snapshot_incomplete = False

        # A snapshot run can be split across receipt timestamps. An initially
        # empty side may be completed by its continuation, but ordinary deltas
        # cannot repair a book once a previously initialized touch goes empty.
        if reason and not (reason == "empty_side" and self._snapshot_incomplete):
            self._awaiting_snapshot = True
            self._snapshot_incomplete = False
        return {
            "symbol": self.symbol,
            "day": self.day,
            "epoch": self.epoch,
            "batch": self.batch,
            "local_us": local_us,
            "exchange_min_us": exchange_min,
            "exchange_max_us": exchange_max,
            "row_first": row_first,
            "row_last": self.row_last,
            "bids": bids,
            "asks": asks,
            "changes": tuple(changes),
            "valid": not reason,
            "reason": reason,
        }


def iter_books(changes, *, state=None):
    """Yield one detached Book per consecutive local receipt timestamp.

    Pass a restored state and resume at the first row after its final complete
    batch. The source remains in file order and may be a one-shot iterator.
    """
    state = BookState() if state is None else state
    for local_us, rows in groupby(changes, key=lambda row: row["local_us"]):
        yield state._apply(local_us, rows)


def decisions(books, symbol, day, spacing_s=10):
    """Yield buy and sell keys on the full UTC day grid with strict as-of joins."""
    if type(spacing_s) is not int or spacing_s <= 0:
        raise ValueError("spacing_s must be a positive integer")
    size = SIZE[symbol]
    start = _midnight(day)
    books = iter(books)
    pending = next(books, None)
    latest = None
    valid_since = None
    for t_us in range(start, start + DAY, spacing_s * SECOND):
        while pending is not None and pending["local_us"] < t_us:
            receipt = pending["local_us"]
            if (pending["symbol"], pending["day"]) != (symbol, day) or receipt < start:
                raise ValueError("books must match the decision symbol and UTC day")
            if latest is not None and receipt <= latest["local_us"]:
                raise ValueError("books must arrive in strictly increasing local order")
            if not pending["valid"]:
                valid_since = None
            elif (valid_since is None or pending["epoch"] != latest["epoch"]
                  or receipt - latest["local_us"] > STALE_US):
                valid_since = receipt
            latest = pending
            pending = next(books, None)

        receipt = latest["local_us"] if latest else None
        age = t_us - receipt if receipt is not None else None
        bid = latest["bids"][0] if latest and latest["bids"] else None
        ask = latest["asks"][0] if latest and latest["asks"] else None
        if latest is None:
            reason = "no_book"
        elif not latest["valid"]:
            reason = latest["reason"]
        elif age > STALE_US:
            reason = "stale_depth"
        elif t_us - valid_since < WARMUP_US:
            reason = "warmup"
        elif size * 100 >= min(bid[1], ask[1]):
            reason = "child_too_large"
        else:
            reason = ""

        fields = {
            "symbol": symbol,
            "day": day,
            "t_us": t_us,
            "epoch": latest["epoch"] if latest else None,
            "input_end_us": receipt,
            "batch": latest["batch"] if latest else None,
            "age_us": age,
            "size": size,
            "bid_px": bid[0] if bid else None,
            "ask_px": ask[0] if ask else None,
            "mid2": bid[0] + ask[0] if bid and ask else None,
            "eligible": not reason,
            "reason": reason,
        }
        for side in ("buy", "sell"):
            yield dict(fields, side=side)


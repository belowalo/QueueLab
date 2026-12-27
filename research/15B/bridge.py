"""Fictional lifecycle -> clean audit and Study 5 matrix. No archive interface.

Method context Adam Marszałek (2023), WSELOB-2017 V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1 · https://creativecommons.org/licenses/by/4.0/
Changes: generated event replay, audit masks and reflected depth inputs.
"""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import date, time
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "research/14B"), str(ROOT / "research/14D")]
import eligibility as audit
import transfer
import numpy as np
from queuelab.warsaw_book import _Replay
from queuelab.warsaw_targets import VIEWS, feature_values

DAY = date(2032, 1, 12)
T = audit.utc_ns(DAY, time(10))
STEP = audit.STEP
FIELDS = tuple(transfer.COUNT_FIELDS[1:])
if FIELDS != tuple(VIEWS["aggregate_with_count"]) or len(FIELDS) != 43:
    raise ValueError("count schema drift")


@dataclass(frozen=True)
class Message:
    ns: int
    action: bytes
    oid: int
    side: int
    price: int
    size: int
    total: int
    count: int

    def row(self):
        return (0, self.ns, 0, 1, 1, self.price, self.total, self.size,
                self.oid, self.count, self.side, b"2", self.action, 4)


def generated():
    start = T - 3 * STEP
    events = [Message(start, b"F", 0, 1, 0, 0, 0, 0)]
    for rank in range(5):
        events.append(Message(start, b"A", rank+1, 1, 10000-rank, 10+rank, 10+rank, 1))
        events.append(Message(start, b"A", rank+11, 2, 10002+rank, 20+rank, 20+rank, 1))
    events.append(Message(start, b"A", 21, 5, 10002, 4, 24, 2))
    for i in range(-2, 602):
        events.append(Message(T+i*STEP, b"M", 5, 1, 9996, 14, 14, 1))
    events.extend([
        Message(T-1, b"M", 1, 1, 10000, 8, 8, 1),
        Message(T, b"M", 1, 1, 10000, 4, 4, 1),
        Message(T, b"D", 21, 5, 10002, 4, 20, 1),
        Message(T+STEP, b"D", 1, 1, 10000, 4, 0, 0),
        Message(T+STEP+1, b"A", 22, 1, 10000, 10, 10, 1),
    ])
    return tuple(sorted(events, key=lambda e: e.ns))


class Replay:
    def __init__(self, events, **options):
        self.times, self.books, states = [], [], []
        replay = _Replay(audit.utc_ns(DAY, time(9)))
        for stamp, group in groupby(events, key=lambda event: event.ns):
            if type(stamp) is not int:
                raise ValueError("integer timestamp required")
            messages = tuple(group)
            replay.apply_group(stamp, [event.row() for event in messages])
            # One terminal state per tied group, preserving reset even after recovery.
            book = replay.snapshot(stamp + 1)
            self.times.append(stamp)
            self.books.append(book)
            def levels(side):
                return tuple((price, sum(q for q, _ in orders)) for price, orders in book[side].items())
            states.append(audit.State(stamp, levels("bids"), levels("asks"),
                                     any(e.action == b"F" for e in messages),
                                     book["valid"] or book["reason"] == "locked_or_crossed"))
        bounds = (self.times[0], self.times[-1]) if states else None
        self.fixture = audit.Fixture(DAY, tuple(states), bounds, **options)

    def before(self, cutoff):
        index = bisect_left(self.times, cutoff)
        if not index:
            return None
        return dict(self.books[index-1], t_ns=cutoff)

    def inputs(self, cutoff):
        """Strict-prefix inputs alone, with neither future-dependent masks nor outcomes."""
        start, old = self.before(cutoff), self.before(cutoff - STEP)
        if not start or not old or not start["valid"] or not old["valid"] or start["epoch"] != old["epoch"]:
            return None, "invalid_prefix"
        if not start["bids"] or not start["asks"]:
            return None, "no_two_sided_spread"
        raw = feature_values(start, old)
        columns = {name: np.array([raw[name], raw[name]], dtype=float) for name in FIELDS}
        return transfer.normalize(columns, np.array([0, 1])), None

    def join(self, lag=0, strict=False):
        """Synthetic audit only. Label/reason fields stay outside numeric vectors."""
        for row in audit.ledger(self.fixture, lag_ns=lag, strict_phase=strict):
            cutoff = row["t_ns"] - lag
            matrix, issue = self.inputs(cutoff)
            if issue:
                row["input_reasons"].append(issue)
                row["paired"] = False
            key = ("SYNTH-BOOK", row["session"], row["t_ns"], row["side"])
            vector = None if row["input_reasons"] else matrix[int(row["side"] == "ask")].copy()
            yield key, vector, row


def receipt():
    generated_book = Replay(generated())
    output = {"synthetic": True, "production_access": False, "columns": [*FIELDS, "is_ask"]}
    for lag in (0, 100_000_000):
        digest = hashlib.sha256()
        rows = []
        support = Counter()
        for key, values, info in generated_book.join(lag):
            rows.append(info)
            if values is not None:
                support.update(name for name, value in zip(output["columns"], values, strict=True)
                               if np.isfinite(value))
                digest.update(json.dumps([key, [None if np.isnan(v) else float(v) for v in values]], allow_nan=False,
                                         separators=(",", ":")).encode() + b"\n")
        output[str(lag)] = {**audit.summarize(rows, DAY), "support": dict(support),
                            "feature_hash": digest.hexdigest()}
    return output


if __name__ == "__main__":
    print(json.dumps(receipt(), sort_keys=True, indent=2, allow_nan=False))

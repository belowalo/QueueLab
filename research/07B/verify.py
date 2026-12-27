"""Verify the six PEKAO sessions and report only aggregate diagnostics.

Adam Marszałek (2023), WSELOB-2017, Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Transformation: independently replay visible orders, compare snapshots and count
fixed-price displayed depth loss at the frozen 30-second endpoint.
"""
import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import hashlib
import json
from time import perf_counter

from queuelab.warsaw_book import DAYS, _Replay, _age_start, _iter_snapshots, _read_day, snapshots

NS = 10**9
STEP = 30 * NS


def times(day):
    start = _age_start(day) + 3600 * NS
    return range(start, start + 5 * 3600 * NS + STEP, STEP)


def peak_memory():
    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )],
        ]

    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    counters = ctypes.windll.psapi.GetProcessMemoryInfo
    counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    counters.restype = wintypes.BOOL
    result = ProcessMemory()
    result.cb = ctypes.sizeof(result)
    if not counters(get_process(), ctypes.byref(result), result.cb):
        raise ctypes.WinError()
    return round(result.peak_working_set / 2**20, 2)


def update_digest(digest, record):
    digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii"))
    digest.update(b"\n")


def reference(rows, schedule, age_cutoff):
    """Straight prefix scan with order state only, recomputing each full book."""
    active = {}
    position = 0
    for target in schedule:
        while position < len(rows) and rows[position][1] < target:
            row = rows[position]
            position += 1
            code = row[12]
            if code == b"F":
                active.clear()
                continue
            key = (row[4], row[3], row[8])
            if code == b"D":
                del active[key]
                continue
            assert row[13] == 2
            normalized_side = "bids" if row[10] == 1 else "asks"
            price = row[5] * 100
            quantity = row[7]
            opened = None
            if code == b"A" and row[1] >= age_cutoff:
                opened = row[1]
            if code == b"M":
                old_side, old_price, old_quantity, old_opened = active[key]
                assert (normalized_side, price) == (old_side, old_price)
                assert quantity < old_quantity
                opened = old_opened
            active[key] = (normalized_side, price, quantity, opened)
        book = {"bids": [], "asks": []}
        for side, price, quantity, opened in active.values():
            if price > 0:
                book[side].append((price, quantity, opened))
        yield book


def outcomes(book):
    counts = Counter()
    for start, end in zip(book, book[1:]):
        for side in ("bids", "asks"):
            if not start["valid"] or not end["valid"]:
                counts["unknown_invalid_snapshot"] += 1
            elif start["epoch"] != end["epoch"]:
                counts["unknown_epoch_change"] += 1
            elif not start[side]:
                counts["unknown_empty_start_side"] += 1
            else:
                price = (max if side == "bids" else min)(start[side])
                initial = sum(qty for qty, _ in start[side][price])
                final = sum(qty for qty, _ in end[side].get(price, ()))
                counts["loss" if 2 * final <= initial else "no_loss"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-only", action="store_true")
    args = parser.parse_args()
    timer = perf_counter()
    digest = hashlib.sha256()
    for day in DAYS:
        started = perf_counter()
        schedule = times(day)
        if args.hash_only:
            for record in snapshots(day, schedule):
                update_digest(digest, record)
            continue

        public = list(snapshots(day, schedule))
        elapsed = perf_counter() - started
        rows = _read_day(day)
        engine = _Replay(_age_start(day))
        full_schedule = [*schedule, rows[-1][1] + 1]
        audited = list(_iter_snapshots(rows, full_schedule, engine))
        assert audited[:-1] == public
        assert len(public) == 601 and engine.stats["rows"] == len(rows)
        assert all(s["last_event_ns"] < s["t_ns"] for s in public)
        for snapshot, expected in zip(public, reference(rows, schedule, _age_start(day)), strict=True):
            update_digest(digest, snapshot)
            for side in ("bids", "asks"):
                actual = [(price, q, opened) for price, values in snapshot[side].items()
                          for q, opened in values]
                assert Counter(actual) == Counter(expected[side])
        print(json.dumps({
            "day": day, "public_seconds": round(elapsed, 3), "rows": len(rows),
            "snapshot_reasons": Counter(s["reason"] or "valid" for s in public),
            "outcomes": outcomes(public), "audit": engine.stats,
            "pending_at_close": len(engine.aggregate_uncertainty),
            "longest_recovery_ns": engine.longest_recovery_ns,
        }, sort_keys=True), flush=True)
    print(json.dumps({"snapshots_sha256": digest.hexdigest(),
                      "wall_seconds": round(perf_counter() - timer, 3),
                      "peak_working_set_mib": peak_memory()}))


if __name__ == "__main__":
    main()


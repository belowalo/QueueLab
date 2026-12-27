"""CPU-only timing of the six WSELOB-2017 PEKAO development dates.

Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Changes: replay local order events, time processing stages and verify snapshots.
"""
import argparse
import cProfile
from collections import Counter
import ctypes
from ctypes import wintypes
from itertools import groupby
import json
import pstats
from time import perf_counter, process_time

from queuelab import warsaw_book as book
from queuelab.warsaw_targets import STEP_NS, grid


def schedule(day):
    times = grid(day)
    return range(times.start - STEP_NS, times.stop, STEP_NS)


def peak_mib():
    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )],
        ]

    process_handle = ctypes.windll.kernel32.GetCurrentProcess
    process_handle.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not query(process_handle(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return round(counters.peak_working_set / 2**20, 2)


def run(adapter):
    days = {}
    for day in book.DAYS:
        start = perf_counter()
        cpu = process_time()
        snapshots = 0
        invalid = 0
        for snapshot in adapter(day, schedule(day)):
            snapshots += 1
            invalid += not snapshot["valid"]
        if snapshots != len(schedule(day)):
            raise RuntimeError(f"wrong snapshot count for {day}: {snapshots}")
        days[day] = {
            "wall_s": perf_counter() - start, "cpu_s": process_time() - cpu,
            "snapshots": snapshots, "invalid": invalid,
        }
    return days


def run_stages():
    """Time ingest and replay separately, excluding the other stage's work."""
    totals = Counter()
    days = {}
    for day in book.DAYS:
        started = perf_counter()
        before_cpu = process_time()
        h5py = book._h5py()
        with h5py.File(book._ROOT / book._SOURCE, "r") as file:
            table = file[f"d{day}"]["table"]
            if table.dtype.names != book._FIELDS:
                raise ValueError("unexpected PEKAO order schema")
            array = table[:]
        read_wall = perf_counter() - started
        read_cpu = process_time() - before_cpu
        started = perf_counter()
        before_cpu = process_time()
        rows = array.tolist()
        del array
        convert_wall = perf_counter() - started
        convert_cpu = process_time() - before_cpu

        state = book._Replay(book._age_start(day))
        groups = groupby(rows, key=lambda row: row[1])
        cursor = next(groups, None)
        apply_wall = apply_cpu = format_wall = format_cpu = 0.0
        snapshots = invalid = 0
        for t_ns in schedule(day):
            started = perf_counter()
            before_cpu = process_time()
            while cursor is not None and cursor[0] < t_ns:
                state.apply_group(*cursor)
                cursor = next(groups, None)
            apply_wall += perf_counter() - started
            apply_cpu += process_time() - before_cpu
            started = perf_counter()
            before_cpu = process_time()
            snapshot = state.snapshot(t_ns)
            format_wall += perf_counter() - started
            format_cpu += process_time() - before_cpu
            snapshots += 1
            invalid += not snapshot["valid"]
        stages = {
            "table_rows": len(rows), "applied_rows": state.stats["rows"],
            "hdf5_wall_s": read_wall, "hdf5_cpu_s": read_cpu,
            "convert_wall_s": convert_wall, "convert_cpu_s": convert_cpu,
            "replay_wall_s": apply_wall, "replay_cpu_s": apply_cpu,
            "format_wall_s": format_wall, "format_cpu_s": format_cpu,
            "snapshots": snapshots, "invalid": invalid,
        }
        days[day] = stages
        totals.update(stages)
        # Release the iterator and rows together so adjacent days never coexist.
        del rows, groups, cursor, state, snapshot
    return {"days": days, "totals": dict(totals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("baseline", "variant", "stages", "profile"))
    args = parser.parse_args()
    if args.task == "stages":
        results = run_stages()
    else:
        adapter = book.snapshots
        if args.task == "variant":
            from variant import snapshots
            adapter = snapshots
        profiler = cProfile.Profile() if args.task == "profile" else None
        if profiler is not None:
            profiler.enable()
        days = run(adapter)
        if profiler is not None:
            profiler.disable()
            pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(25)
            pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(20)
        results = {
            "days": days,
            "totals": {key: sum(values[key] for values in days.values()) for key in
                       ("wall_s", "cpu_s", "snapshots", "invalid")},
        }
    results["task"] = args.task
    results["peak_process_working_set_mib"] = peak_mib()
    results["source"] = (
        "Adam Marszalek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1, "
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Local order replay and timing."
    )
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()


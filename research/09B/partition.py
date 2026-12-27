"""Private date-partition driver for the locked 07B Warsaw replay.

Adam Marszałek (2023), WSELOB-2017, Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Changes: local strict-prefix reconstruction, serialization, and quality logging.
"""
import argparse
from collections import Counter
import ctypes
from datetime import date, datetime, time, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter, process_time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "private/runs/09B"
ARCHIVE = ROOT / "private/runs/07/PEKAO_lob_2017_zlib.h5"
ADAPTER = ROOT / "src/queuelab/warsaw_book/__init__.py"
SOURCE_SHA = "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6"
ADAPTER_SHA = "e67ce19bd7654d998df15f318ca42c8f202415b25b893dd6d2f7e8f1690c84d2"
REFERENCE = {
    "20170102": "10832b6cb41586cb15ccc13cb8a6f1571425955937e361f56d205816462166d9",
    "20170103": "1ddab66102004101ebba38abae0a6d6936e12248d49c48135ea5cc08664d4648",
    "20170104": "7d2dd8300d6fea3796432a402f2b2dfec3a474ea06c24ed197faea21cb8b3b42",
    "20170105": "a9270dcd90a3e8ed5e2a7941e8d6bed230c56f93b773944991e2ac11f591687f",
    "20170109": "d7aa1b4965d058f927a784c17062ca96b343dfc7ccd24e0bb3101d9117a6ffc1",
    "20170110": "d0110b4c9ffcb7eb3b6950f17843f6a94f58f407c0e207da2b601ff04539fc1a",
}
GRID_SHA = "883951e41d3de83a9d36d2ec8085f0d3463ab920ffae8eda309fb33dab4d6b4b"
WARMUP_SHA = "09af0490c12376d4dd07769fe036934f24d25f5f6d4c899827892a44beab9149"
NS = 10**9
STEP = 30 * NS
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SOURCE = {
    "author": "Adam Marszałek", "year": 2023, "dataset": "WSELOB-2017",
    "release": "Mendeley Data V1", "doi": "https://doi.org/10.17632/3g4mhdp899.1",
    "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Strict-prefix displayed book reconstruction, daily serialization and quality logs.",
}


def approved_dates(requested):
    days = tuple(requested)
    if not days or any(day not in REFERENCE for day in days):
        raise ValueError("supply explicit dates from the six approved PEKAO sessions")
    if len(set(days)) != len(days):
        raise ValueError("duplicate requested dates")
    return tuple(sorted(days))


def grid(local_date: date):
    warsaw = ZoneInfo("Europe/Warsaw")

    def cutoff(wall: time):
        utc = datetime.combine(local_date, wall, tzinfo=warsaw).astimezone(timezone.utc)
        elapsed = utc - EPOCH
        return (elapsed.days * 86400 + elapsed.seconds) * NS

    return range(cutoff(time(9, 59, 30)), cutoff(time(15)) + STEP, STEP)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def durable_write(path, records):
    with path.open("xb") as stream:
        for payload in records:
            stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def phase_issues(snapshot, phase=None, max_silence_ns=None):
    """An optional approved phase/gap policy is injectable only in library fixtures."""
    issues = []
    if phase is None:
        issues.append("phase_unverified")
    elif phase != "continuous":
        issues.append("phase_not_continuous")
    last = snapshot["last_event_ns"]
    if last is None:
        issues.append("no_observed_event")
    elif max_silence_ns is not None and snapshot["t_ns"] - last > max_silence_ns:
        issues.append("gap_limit_exceeded")
    return issues


def peak_working_set_bytes():
    class Memory(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7),
        ]

    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(Memory), ctypes.c_uint32)
    query.restype = ctypes.c_int
    memory = Memory()
    memory.size = ctypes.sizeof(memory)
    if not query(handle(), ctypes.byref(memory), memory.size):
        raise ctypes.WinError()
    return memory.peak


def summarize(records, times):
    """Validate chronology and count replay exclusions without changing snapshots."""
    invalid = Counter()
    coverage = Counter()
    exclusions = Counter()
    previous = None
    max_staleness = 0
    transitions = 0
    for index, (cutoff, snapshot) in enumerate(zip(times, records, strict=True)):
        last = snapshot["last_event_ns"]
        if snapshot["t_ns"] != cutoff or (last is not None and last >= cutoff):
            raise ValueError("snapshot cutoff or strict prefix mismatch")
        for issue in phase_issues(snapshot):
            coverage[issue] += 1
        if last is not None:
            max_staleness = max(max_staleness, cutoff - last)
        if not snapshot["valid"]:
            invalid[snapshot["reason"] or "unspecified"] += 1
        if previous is not None:
            transitions += previous["epoch"] != snapshot["epoch"]
        # The warmup feeds flow but never serves as an outcome origin.
        if index >= 2:
            for side in ("bids", "asks"):
                if not previous["valid"]:
                    exclusions["invalid_start"] += 1
                elif not previous[side]:
                    exclusions["empty_start_side"] += 1
                elif not snapshot["valid"]:
                    exclusions["invalid_end"] += 1
                elif previous["epoch"] != snapshot["epoch"]:
                    exclusions["epoch_change"] += 1
        previous = snapshot
    return {
        "snapshot_invalid_reasons": dict(invalid), "side_outcome_exclusions": dict(exclusions),
        "coverage_flags": dict(coverage), "max_last_event_staleness_ns": max_staleness,
        "epoch_transitions": transitions, "scheduled_side_outcomes": 2 * (len(times) - 2),
    }


def read_states(path):
    with path.open("rb") as stream:
        yield from map(json.loads, stream)


def verify_partition(destination, contract, times):
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError("partition must be a local committed directory")
    state = destination / "snapshots.jsonl"
    receipt = destination / "manifest.json"
    manifest_checksum = destination / "manifest.sha256"
    if any(path.is_symlink() or not path.is_file() for path in (state, receipt, manifest_checksum)):
        raise ValueError("partition files must be local regular files")
    require_hash(receipt, manifest_checksum.read_text(encoding="ascii").strip())
    manifest = json.loads(receipt.read_bytes())
    if manifest["contract"] != contract or manifest["source"] != SOURCE:
        raise ValueError(f"partition contract differs: {destination.name}")
    require_hash(state, contract["snapshot_sha256"])
    if manifest["quality"] != summarize(read_states(state), times):
        raise ValueError(f"partition quality summary differs: {destination.name}")
    return manifest


def partition(root, contract, times, adapter, resources):
    day = contract["day"]
    destination = root / day
    if destination.exists() or destination.is_symlink():
        return "reused", verify_partition(destination, contract, times)

    # A unique same-volume directory keeps incomplete writes outside committed names.
    stage = Path(tempfile.mkdtemp(dir=root, prefix=f".{day}.pending-"))
    started = perf_counter()
    cpu_before = process_time()
    states = stage / "snapshots.jsonl"
    durable_write(states, (encode(state) for state in adapter(day, times)))
    require_hash(states, contract["snapshot_sha256"])
    quality = summarize(read_states(states), times)
    manifest = {
        "contract": contract, "quality": quality, "source": SOURCE,
        "resource": {
            "wall_s": perf_counter() - started, "cpu_s": process_time() - cpu_before,
            "process_peak_working_set_bytes": resources(), "snapshot_bytes": states.stat().st_size,
        },
    }
    manifest_bytes = encode(manifest)
    durable_write(stage / "manifest.json", (manifest_bytes,))
    checksum = hashlib.sha256(manifest_bytes).hexdigest() + "\n"
    durable_write(stage / "manifest.sha256", (checksum.encode("ascii"),))
    try:
        stage.rename(destination)
    except OSError:
        # A second invocation may have committed the identical date concurrently.
        if not destination.exists():
            raise
        return "reused", verify_partition(destination, contract, times)
    return "written", manifest


def run(requested, run_name):
    days = approved_dates(requested)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", run_name):
        raise ValueError("run name must be a simple identifier")
    output = RUNS / run_name
    if output.resolve() != output:
        raise ValueError("output must stay in the assigned private runs directory")
    require_hash(ARCHIVE, SOURCE_SHA)
    require_hash(ADAPTER, ADAPTER_SHA)
    from queuelab import warsaw_book

    if Path(warsaw_book.__file__).resolve() != ADAPTER or warsaw_book._ROOT / warsaw_book._SOURCE != ARCHIVE:
        raise ValueError("unexpected original adapter or input path")
    output.mkdir(parents=True, exist_ok=True)
    combined, main_grid = hashlib.sha256(), hashlib.sha256()
    receipt = {"source": SOURCE, "days": {}, "continuous_trading": "provisional"}
    for day in days:
        times = grid(date.fromisoformat(day))
        contract = {
            "format_version": 1, "day": day, "snapshot_sha256": REFERENCE[day],
            "source_sha256": SOURCE_SHA, "adapter_sha256": ADAPTER_SHA, "timezone": "Europe/Warsaw",
            "phase_policy": "provisional_no_status_or_heartbeat", "first_t_ns": times.start,
            "last_t_ns": times[-1], "step_ns": STEP, "snapshots": len(times),
        }
        status, manifest = partition(output, contract, times, warsaw_book.snapshots,
                                     peak_working_set_bytes)
        receipt["days"][day] = {
            "status": status, "manifest": manifest,
            "pending_directories": sum(1 for _ in output.glob(f".{day}.pending-*")),
        }
        with (output / day / "snapshots.jsonl").open("rb") as stream:
            combined.update(next(stream))
            for line in stream:
                combined.update(line)
                main_grid.update(line)
    receipt["with_warmup_sha256"] = combined.hexdigest()
    receipt["without_warmup_sha256"] = main_grid.hexdigest()
    if days == tuple(REFERENCE) and (
        receipt["with_warmup_sha256"] != WARMUP_SHA or receipt["without_warmup_sha256"] != GRID_SHA
    ):
        raise ValueError("combined replay does not match the original digest")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", required=True, nargs="+", choices=tuple(REFERENCE))
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.dates, args.run), sort_keys=True))


if __name__ == "__main__":
    main()


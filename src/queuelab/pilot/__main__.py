"""Run QueueLab 05 locally from the project root."""

from datetime import date
from fractions import Fraction
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import time

from queuelab import book, ingest
from queuelab.pilot import DAY, assess, audit_tape, run_tape

OUT = Path("private/pilot")
DISCOVERY = (("BTCUSDT", "2024-01-01"), ("ETHUSDT", "2024-01-01"), ("BTCUSDT", "2024-02-01"))
FEEDS = ("incremental_book_L2", "trades")


def sha(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=encode)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def encode(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(type(value))


def inputs(hashes):
    expected = {}
    prereqs = [Path(f"coordination/handoffs/{job:02}.md") for job in range(1, 5)]
    for path in prereqs:
        text = path.read_text(encoding="utf-8-sig")
        if "**PASS**" not in text:
            raise ValueError(f"missing PASS receipt in {path}")
        expected.update({target: digest for digest, target in re.findall(r"^([a-f0-9]{64})  (.+)$",
                                                                        text, re.MULTILINE)})
    for line in Path("private/manifests/pilot/sha256.txt").read_text().splitlines():
        digest, target = line.split(maxsplit=1)
        expected[target] = digest
    for target, digest in expected.items():
        if target.startswith("private/raw/"):
            continue
        if sha(target) != digest:
            raise ValueError(f"upstream digest mismatch in {target}")
    ruling = Path("coordination/decisions/pilot-rules.md")
    for path in [*prereqs, ruling, Path("Protocol.md"), *sorted(Path("src/queuelab/pilot").glob("*.py"))]:
        hashes[path.as_posix()] = sha(path)
    hashes.update({target: digest for target, digest in expected.items() if not target.startswith("private/raw/")})
    manifest = read("private/manifests/pilot/files.json")
    audit = read("private/manifests/pilot/audit.json")
    probe = {row["sha256"]: row for row in read("probe.json")}
    approved = {(symbol, day, feed) for symbol, day in DISCOVERY for feed in FEEDS}
    entries = {(row["symbol"], row["day"], row["feed"]): row for row in manifest}
    audits = {row["path"]: row for row in audit}
    if len(manifest) != 6 or set(entries) != approved:
        raise ValueError("unexpected discovery manifest")
    for (symbol, day, feed), row in entries.items():
        path = Path(f"private/raw/pilot/{feed}/{day}/{symbol}.csv.gz")
        if row["path"] != path.as_posix() or path.resolve() != Path.cwd().resolve() / path:
            raise ValueError("unexpected discovery file path")
        digest = sha(path)
        control = probe.get(digest)
        note = audits[row["path"]]
        if (digest != row["sha256"] or digest != expected[row["path"]] or not control
                or control["bytes"] != path.stat().st_size
                or not control["rows"] == note["rows"] == row["rows"]
                or any(note[name] != 0 for name in ("local_inversions", "duplicate_trade_ids", "negative_offsets"))):
            raise ValueError(f"frozen integrity controls disagree for {path}")
        hashes[path.as_posix()] = digest
        row["trade_end"] = note["local_max_us"]
    return entries


def run(entries, horizon, spacing, previous=None):
    tapes = []
    trace_budget = 10
    for symbol, day in DISCOVERY:
        depth, prints = (entries[symbol, day, feed] for feed in FEEDS)
        midnight = (date.fromisoformat(day) - date(1970, 1, 1)).days * DAY
        print(f"Starting {symbol} {day}, {horizon}s", flush=True)
        started = time.perf_counter()
        tape = run_tape(ingest.iter_changes(depth["path"]), ingest.iter_trades(prints["path"]),
                        symbol, day, midnight, horizon, spacing, trace_budget, prints["trade_end"])
        if tape["inputs"] != {"changes": depth["rows"], "trades": prints["rows"]}:
            raise ValueError("full replay input counts differ from verified metadata")
        if previous is None:
            tape.update(audit_tape(book.iter_books(ingest.iter_changes(depth["path"])),
                                   ingest.iter_trades(prints["path"])))
        else:
            prior = next(t for t in previous if (t["symbol"], t["day"]) == (symbol, day))
            tape.update({name: prior[name] for name in ("volume", "excluded_volume")})
        trace_budget -= len(tape["traces"])
        tape["wall_seconds"] = time.perf_counter() - started
        write(OUT / f"{symbol}-{day}-{horizon}s.json", tape)
        tapes.append(tape)
        print(f"Finished {symbol} {day}, {horizon}s "
              f"in {tape['wall_seconds']:.2f}s, base {tape['scenarios']['base']}", flush=True)
    return tapes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verdict = dict(schema_version=1, decision="BLOCKED", sha256={}, stages=[])
    try:
        entries = inputs(verdict["sha256"])
        base = run(entries, 5, 10)
        result = assess(base)
        verdict["stages"].append(dict(horizon_s=5, spacing_s=10, **result))
        decision = result["disposition"]
        if decision == "SUPPORT_ONLY":
            fallback = assess(run(entries, 15, 20, previous=base))
            verdict["stages"].append(dict(horizon_s=15, spacing_s=20, **fallback))
            decision = {"PASS": "PASS_15S", "BLOCKED": "BLOCKED"}.get(fallback["disposition"], "SWITCH")
        elif decision == "PASS":
            decision = "PASS_5S"
        verdict["decision"] = decision
        for stage in verdict["stages"]:
            for symbol, day in DISCOVERY:
                path = OUT / f"{symbol}-{day}-{stage['horizon_s']}s.json"
                verdict["sha256"][path.as_posix()] = sha(path)
    except Exception as error:
        verdict["blocker"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write(OUT / "verdict.json", verdict)
        print(f"Pilot decision {verdict['decision']}", flush=True)


if __name__ == "__main__":
    main()

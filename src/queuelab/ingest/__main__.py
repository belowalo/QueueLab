"""Fetch the frozen pilot and publish its verified manifest."""

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from . import DAY_US, HEADERS, iter_changes, iter_trades

URL = re.compile(
    r"https://datasets\.tardis\.dev/v1/binance/(trades|incremental_book_L2)"
    r"/2024/(01|02)/01/(BTCUSDT|ETHUSDT)\.csv\.gz"
)
CHUNK = 1024 * 1024


class PilotRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source, target = urlsplit(req.full_url), urlsplit(newurl)
        if (URL.fullmatch(req.full_url) and target.scheme == "https"
                and target.netloc == "s3.us-east-1.wasabisys.com"
                and target.path == "/datasets.tardis.dev" + source.path):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def _pilot(root):
    entries = json.loads((root / "probe.json").read_text(encoding="utf-8-sig"))
    expected = {(feed, month, symbol) for feed in HEADERS
                for month, symbol in (("01", "BTCUSDT"), ("01", "ETHUSDT"), ("02", "BTCUSDT"))}
    result = []
    for entry in entries:
        match = URL.fullmatch(entry["url"])
        if match is None or match.groups() not in expected:
            raise ValueError("unexpected or duplicate pilot URL")
        feed, month, symbol = match.groups()
        expected.remove(match.groups())
        if entry["header"] != ",".join(HEADERS[feed]):
            raise ValueError("invalid pilot probe header")
        if not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]):
            raise ValueError("invalid pilot probe digest")
        if any(type(entry[key]) is not int or entry[key] <= 0 for key in ("bytes", "rows")):
            raise ValueError("invalid pilot probe counts")
        day = f"2024-{month}-01"
        path = Path("private/raw/pilot") / feed / day / f"{symbol}.csv.gz"
        result.append((entry, dict(feed=feed, day=day, symbol=symbol, path=path.as_posix())))
    if expected:
        raise ValueError("incomplete pilot URL set")
    return result


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _quarantine(path, root):
    folder = root / "private/raw/pilot/quarantine"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{path.name}.{uuid4().hex}"
    path.replace(target)
    return target


def _transfer(part, entry, opener):
    size = entry["bytes"]
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "QueueLab/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with opener.open(Request(entry["url"], headers=headers), timeout=30) as response:
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("unexpected HTTP content encoding")
        if response.status == 206 and offset:
            wanted = f"bytes {offset}-{size - 1}/{size}"
            if response.headers.get("Content-Range") != wanted:
                raise ValueError("invalid Content-Range")
            mode = "ab"
        elif response.status == 200:
            offset, mode = 0, "wb"
        else:
            raise ValueError(f"unexpected HTTP status {response.status}")
        with part.open(mode) as output:
            while block := response.read(CHUNK):
                offset += len(block)
                if offset > size:
                    output.write(block)
                    raise ValueError("response exceeds expected size")
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if offset != size:
            raise OSError(f"short response ({offset}/{size} bytes)")


def _candidate(path, entry, root, opener, attempts=3, delay=time.sleep):
    part = path.with_suffix(".gz.part")
    for candidate in (path, part):
        if candidate.exists():
            size = candidate.stat().st_size
            if size == entry["bytes"] and _digest(candidate) == entry["sha256"]:
                return candidate
            if candidate == path or size >= entry["bytes"]:
                target = _quarantine(candidate, root)
                print(f"Quarantined {target.relative_to(root)}", flush=True)
    for attempt in range(attempts):
        try:
            _transfer(part, entry, opener)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if part.exists() and part.stat().st_size > entry["bytes"]:
                _quarantine(part, root)
                raise
            if attempt + 1 == attempts:
                raise
            print(f"Retrying {path.name}: {exc}", flush=True)
            delay(2**attempt)
        else:
            if _digest(part) != entry["sha256"]:
                target = _quarantine(part, root)
                raise ValueError(f"digest mismatch, quarantined {target.relative_to(root)}")
            return part
    raise AssertionError("expected at least one download attempt")


def _audit(path, item, expected_rows=None, hour=False):
    start = time.perf_counter()
    trades = item["feed"] == "trades"
    read = iter_trades if trades else iter_changes
    count = inversions = exchange_inversions = prior_exchange_day = negative_offsets = duplicates = 0
    previous = None
    trade_ids = set()
    lo_local = hi_local = lo_exchange = hi_exchange = first_snapshot = None
    stop = int(datetime.fromisoformat(item["day"]).replace(tzinfo=UTC).timestamp()) * 1_000_000
    stop += 3_600_000_000
    for record in read(path):
        if record["day"] != item["day"] or record["symbol"] != item["symbol"]:
            raise ValueError("archive identity differs from URL")
        local, exchange = record["local_us"], record["exchange_us"]
        if hour and local >= stop:
            break
        if previous is not None:
            inversions += local < previous[0]
            exchange_inversions += exchange < previous[1]
        previous = local, exchange
        if count == 0:
            lo_local = hi_local = local
            lo_exchange = hi_exchange = exchange
        else:
            lo_local, hi_local = min(lo_local, local), max(hi_local, local)
            lo_exchange, hi_exchange = min(lo_exchange, exchange), max(hi_exchange, exchange)
        prior_exchange_day += exchange // DAY_US < local // DAY_US
        negative_offsets += exchange > local
        if trades:
            trade_id = record["trade_id"]
            duplicates += trade_id in trade_ids
            trade_ids.add(trade_id)
        elif first_snapshot is None and record["snapshot"]:
            first_snapshot = record["row"]
        count += 1
    if expected_rows is not None and count != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, observed {count}")
    elapsed = time.perf_counter() - start
    return dict(rows=count, seconds=elapsed, rows_per_second=round(count / elapsed),
                local_inversions=inversions, exchange_inversions=exchange_inversions,
                prior_exchange_day=prior_exchange_day, negative_offsets=negative_offsets,
                duplicate_trade_ids=duplicates, local_min_us=lo_local, local_max_us=hi_local,
                exchange_min_us=lo_exchange, exchange_max_us=hi_exchange,
                first_snapshot_row=first_snapshot)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "benchmark", "first-hour"))
    args = parser.parse_args()
    root = Path.cwd()
    pilot = _pilot(root)
    if args.command != "fetch":
        _, item = pilot[0]
        print(json.dumps(_audit(root / item["path"], item, hour=args.command == "first-hour")))
        return

    manifest = root / "private/manifests/pilot/files.json"
    lock_path = root / "private/raw/pilot/fetch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        # Windows releases this advisory byte lock on process exit, even after interruption.
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        manifest.unlink(missing_ok=True)
        files, audits = [], []
        opener = build_opener(PilotRedirect())
        for entry, item in pilot:
            path = root / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Checking {item['path']}", flush=True)
            candidate = _candidate(path, entry, root, opener)
            try:
                audit = _audit(candidate, item, entry["rows"])
            except (OSError, EOFError, ValueError, csv.Error, zlib.error) as exc:
                target = _quarantine(candidate, root)
                raise ValueError(f"archive validation failed, quarantined {target.relative_to(root)}") from exc
            if candidate != path:
                candidate.replace(path)
            files.append(dict(item, sha256=entry["sha256"], rows=entry["rows"]))
            audits.append(dict(item, **audit, sha256=entry["sha256"], url=entry["url"],
                               bytes=entry["bytes"], verified_utc=datetime.now(UTC).isoformat(),
                               scale=100_000_000, parser_version=1))
            _write_json(manifest.with_name("audit.json"), audits)
            print(json.dumps(audit), flush=True)
        _write_json(manifest, files)


if __name__ == "__main__":
    main()




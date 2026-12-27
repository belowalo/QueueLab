"""Generate the 06A blocked-run ledger. No network or market-data input."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TERMS = "https://docs.tardis.dev/legal/terms-of-service"
COINBASE_TERMS = "https://www.coinbase.com/legal/market_data"
API = "https://docs.tardis.dev/api/http-api-reference#data-feeds-exchange"
ARCHIVE = "https://docs.tardis.dev/historical-data-details/coinbase"


def coverage():
    for symbol, months in (("BTC-USD", range(4, 10)), ("ETH-USD", (4, 9))):
        for month in months:
            for offset in (0, 720):
                yield {
                    "symbol": symbol,
                    "date_utc": f"2024-{month:02d}-01",
                    "start_utc": f"{offset // 60:02d}:00",
                    "duration_minutes": 1,
                    "execution": "not_requested_license_block",
                    "http_status": "",
                    "sequence_continuous": "",
                    "snapshot_count": "",
                    "snapshot_age_seconds": "",
                    "starting_book": "unverified",
                    "time_to_usable_seconds": "",
                    "body_bytes": "",
                    "elapsed_seconds": "",
                    "peak_rss_bytes": "",
                    "near_touch_opens": "",
                    "near_touch_matches_within_5s": "",
                }


def replay_budget(days, slice_minutes):
    """Request counts when each replay starts at midnight and includes 12:00."""
    requests_for_prefix = (721 + slice_minutes - 1) // slice_minutes
    return {
        "days": days,
        "minutes_through_noon_window": 721 * days,
        "requests_through_noon_window": requests_for_prefix * days,
        "full_day_minutes": 1440 * days,
        "full_day_requests": ((1440 + slice_minutes - 1) // slice_minutes) * days,
    }


def write_ledger():
    rows = list(coverage())
    matrix = ROOT / "coverage.csv"
    with matrix.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "BLOCKED",
        "decision": "NO_GO_UNDER_PUBLIC_TERMS",
        "reason": "Tardis license clauses 9.5 and 23.1(3) restrict the predictive study's use",
        "request_count": 0,
        "data_feed_bytes_transferred": 0,
        "transfer_cap_bytes": 200_000_000,
        "coverage_rows": len(rows),
        "measured_archive_windows": 0,
        "verified_usable_archive_windows": 0,
        "planned_experiment": {
            "exchange": "coinbase",
            "channels": ["full_snapshot", "received", "open", "match", "done", "change"],
            "dates_and_offsets": "coverage.csv",
        },
        "request_count_scenarios": {
            str(slice_minutes): [replay_budget(days, slice_minutes) for days in (6, 24)]
            for slice_minutes in (1, 10)
        },
        "sources": [TERMS, COINBASE_TERMS, API, ARCHIVE],
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), ROOT / "sequence_anchor.py", matrix)
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_ledger()


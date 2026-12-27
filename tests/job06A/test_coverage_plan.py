"""Smoke-test the planned archive coverage ledger and request arithmetic."""

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2] / "research" / "06A"
sys.path.insert(0, str(RESEARCH))
from coverage_plan import coverage, replay_budget


class CoveragePlanTest(unittest.TestCase):
    def test_scope(self):
        rows = list(coverage())
        btc = [(row["date_utc"], row["start_utc"]) for row in rows if row["symbol"] == "BTC-USD"]
        self.assertEqual(btc, [
            (f"2024-{month:02d}-01", start)
            for month in range(4, 10) for start in ("00:00", "12:00")
        ])
        self.assertEqual(sum(row["symbol"] == "ETH-USD" for row in rows), 4)

    def test_unknown_is_not_zero_or_valid(self):
        with (RESEARCH / "coverage.csv").open(encoding="utf-8", newline="") as matrix:
            rows = list(csv.DictReader(matrix))
        self.assertEqual(len(rows), 16)
        for row in rows:
            self.assertEqual(row["starting_book"], "unverified")
            self.assertEqual(row["execution"], "not_requested_license_block")
            for key in ("snapshot_count", "sequence_continuous", "body_bytes", "near_touch_opens"):
                self.assertEqual(row[key], "")

    def test_budget_rounds_each_day_separately(self):
        self.assertEqual(replay_budget(6, 1)["requests_through_noon_window"], 4326)
        self.assertEqual(replay_budget(6, 10)["requests_through_noon_window"], 438)
        self.assertEqual(replay_budget(24, 10)["requests_through_noon_window"], 1752)
        self.assertEqual(replay_budget(24, 10)["full_day_requests"], 3456)

    def test_manifest_digests(self):
        manifest = json.loads((RESEARCH / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["request_count"], 0)
        self.assertEqual(manifest["data_feed_bytes_transferred"], 0)
        for name, expected in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((RESEARCH / name).read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()

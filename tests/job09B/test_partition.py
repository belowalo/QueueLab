"""Generated partition, interruption, phase and DST fixtures."""
from datetime import date, datetime, timezone
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import partition as driver


def snapshot(t_ns, *, epoch=1, last=0, valid=True, reason=None):
    return {
        "t_ns": t_ns, "epoch": epoch, "last_event_ns": last,
        "valid": valid, "reason": reason,
        "bids": {101: ((12, None),)}, "asks": {102: ((8, 0),)},
    }


class GuardTests(unittest.TestCase):
    def test_mixed_sealed_date_and_duplicates_fail_before_integrity_io(self):
        with patch.object(driver, "require_hash") as require_hash:
            for selection in ([], ["20170102", "20170111"], ["20170102"] * 2):
                with self.subTest(selection=selection), self.assertRaises(ValueError):
                    driver.run(selection, "fixture")
            require_hash.assert_not_called()

    def test_invalid_run_path_fails_before_integrity_io(self):
        with patch.object(driver, "require_hash") as require_hash:
            with self.assertRaises(ValueError):
                driver.run(["20170102"], "../escape")
            require_hash.assert_not_called()

    def test_input_integrity_precedes_partition_creation(self):
        with patch.object(driver, "require_hash", side_effect=ValueError("integrity")) as checker:
            with patch.object(Path, "mkdir") as mkdir:
                with self.assertRaisesRegex(ValueError, "integrity"):
                    driver.run(["20170103"], "fixture")
            checker.assert_called_once_with(driver.ARCHIVE, driver.SOURCE_SHA)
            mkdir.assert_not_called()

    def test_dst_transition_days_keep_local_cutoffs(self):
        cases = (
            (date(2024, 3, 30), 8, 14), (date(2024, 3, 31), 7, 13),
            (date(2024, 10, 26), 7, 13), (date(2024, 10, 27), 8, 14),
        )
        for day, warmup_hour, close_hour in cases:
            with self.subTest(day=day):
                grid = driver.grid(day)
                expectation = ((grid[0], warmup_hour, 59, 30), (grid[-1], close_hour, 0, 0))
                self.assertEqual(len(grid), 602)
                self.assertEqual(grid[1] - grid[0], driver.STEP)
                for utc_ns, hour, minute, second in expectation:
                    utc = datetime.fromtimestamp(utc_ns // driver.NS, timezone.utc)
                    self.assertEqual(utc, datetime.combine(day, utc.time(), timezone.utc))
                    self.assertEqual((utc.hour, utc.minute, utc.second), (hour, minute, second))


class QualityTests(unittest.TestCase):
    def test_missing_phase_gap_and_observed_resumption(self):
        state = snapshot(120, last=0)
        self.assertTrue(state["valid"])
        self.assertEqual(driver.phase_issues(state), ["phase_unverified"])
        self.assertEqual(driver.phase_issues(state, max_silence_ns=60),
                         ["phase_unverified", "gap_limit_exceeded"])
        self.assertEqual(driver.phase_issues(state, phase="auction", max_silence_ns=60),
                         ["phase_not_continuous", "gap_limit_exceeded"])
        self.assertEqual(driver.phase_issues(snapshot(121, last=119), "continuous", 60), [])
        self.assertEqual(driver.phase_issues(snapshot(122, last=119)), ["phase_unverified"])

    def test_outcome_exclusions_leave_warmup_out_and_count_resets(self):
        rows = [snapshot(10, valid=False, reason="initializing"), snapshot(20),
                snapshot(30, epoch=2), snapshot(40, epoch=2, valid=False, reason="broken")]
        quality = driver.summarize(rows, [10, 20, 30, 40])
        self.assertEqual(quality["epoch_transitions"], 1)
        self.assertEqual(quality["scheduled_side_outcomes"], 4)
        self.assertEqual(quality["side_outcome_exclusions"], {"epoch_change": 2, "invalid_end": 2})
        self.assertEqual(quality["coverage_flags"], {"phase_unverified": 4})
        self.assertEqual(quality["snapshot_invalid_reasons"], {"initializing": 1, "broken": 1})

    def test_bad_prefix_and_truncated_schedule_fail(self):
        with self.assertRaisesRegex(ValueError, "prefix"):
            driver.summarize([snapshot(10, last=10)], [10])
        with self.assertRaises(ValueError):
            driver.summarize([snapshot(10)], [10, 20])


class TransactionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=driver.RUNS, prefix="fixture-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.times = [10, 20]
        self.records = [snapshot(t) for t in self.times]

    def contract(self, day):
        payload = b"".join(map(driver.encode, self.records))
        return {"day": day, "snapshot_sha256": hashlib.sha256(payload).hexdigest()}

    def test_interrupt_before_rename_then_resume_and_reuse(self):
        requested = self.contract("20170102")
        adapter = lambda day, times: iter(self.records)
        with patch.object(Path, "rename", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                driver.partition(self.root, requested, self.times, adapter, lambda: 0)
        self.assertFalse((self.root / requested["day"]).exists())
        pending, = self.root.glob(".*.pending-*")
        self.assertTrue((pending / "manifest.sha256").is_file())
        status, manifest = driver.partition(self.root, requested, self.times, adapter, lambda: 0)
        self.assertEqual(status, "written")
        with patch.object(driver, "durable_write", side_effect=AssertionError("reused write")):
            status, reused = driver.partition(self.root, requested, self.times, None, None)
        self.assertEqual(status, "reused")
        self.assertEqual(reused, manifest)

    def test_corruption_rejected_without_overwrite(self):
        requested = self.contract("20170103")
        adapter = lambda day, times: iter(self.records)
        driver.partition(self.root, requested, self.times, adapter, lambda: 0)
        committed = self.root / requested["day"]
        for name in ("snapshots.jsonl", "manifest.json"):
            path = committed / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                driver.partition(self.root, requested, self.times, None, None)
            self.assertEqual(path.read_bytes(), original + b"\n")
            path.write_bytes(original)

    def test_days_each_use_own_adapter_invocation(self):
        calls = []

        def adapter(day, times):
            calls.append((day, times))
            yield from self.records

        for day in ("20170102", "20170103"):
            driver.partition(self.root, self.contract(day), self.times, adapter, lambda: 0)
        self.assertEqual(calls, [("20170102", self.times), ("20170103", self.times)])


if __name__ == "__main__":
    unittest.main()


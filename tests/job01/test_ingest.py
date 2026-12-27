import gzip
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.request import Request

from queuelab import ingest
from queuelab.ingest.__main__ import PilotRedirect, _candidate, _pilot, _transfer


class Response(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


class Opener:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.ranges = []

    def open(self, request, timeout):
        self.ranges.append(request.get_header("Range"))
        return next(self.responses)


class PilotTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "fixture.csv.gz"

    def archive(self, feed, *rows):
        header = ",".join(ingest.HEADERS[feed])
        self.path.write_bytes(gzip.compress(("\n".join((header, *rows)) + "\n").encode()))

    def test_pilot_scope(self):
        entries = _pilot(Path.cwd())
        self.assertEqual(len(entries), 6)
        self.assertTrue(all(item["day"].startswith("2024-") for _, item in entries))

    def test_sealed_date_rejected(self):
        entries = json.loads(Path("probe.json").read_text())
        entries[0]["url"] = entries[0]["url"].replace("/2024/", "/2025/")
        (self.root / "probe.json").write_text(json.dumps(entries))
        with self.assertRaisesRegex(ValueError, "pilot URL"):
            _pilot(self.root)

    def test_redirect_stays_on_the_same_archive(self):
        entry, _ = _pilot(Path.cwd())[0]
        source = Request(entry["url"], headers={"Range": "bytes=2-"})
        signed = entry["url"].replace("datasets.tardis.dev", "s3.us-east-1.wasabisys.com/datasets.tardis.dev")
        redirect = PilotRedirect().redirect_request
        target = redirect(source, None, 302, "", {}, signed + "?signature=synthetic")
        self.assertEqual(target.get_header("Range"), "bytes=2-")
        self.assertIsNone(redirect(source, None, 302, "", {}, signed.replace("/2024/", "/2025/")))
        self.assertIsNone(redirect(source, None, 302, "", {}, signed.replace("wasabisys.com", "evil.invalid")))

    def test_midnight_and_ties_keep_file_order(self):
        self.archive("trades",
                     "binance,BTCUSDT,1704067199999999,1704067200000000,9,buy,1.000000010,0.1",
                     "binance,BTCUSDT,1704067199999998,1704067200000000,8,sell,2,0.2",
                     "binance,BTCUSDT,1704067199999999,1704067200000001,9,buy,1.00000001,0.1")
        events = list(ingest.iter_trades(self.path))
        self.assertEqual([r["trade_id"] for r in events], ["9", "8", "9"])
        self.assertEqual([r["row"] for r in events], [1, 2, 3])
        self.assertEqual(events[0]["day"], "2024-01-01")
        self.assertEqual((events[0]["px"], events[0]["qty"]), (100000001, 10000000))

    def test_duplicate_conflict(self):
        self.archive("trades",
                     "binance,BTCUSDT,1704067200000000,1704067200000000,9,buy,1,1",
                     "binance,BTCUSDT,1704067200000000,1704067200000001,9,buy,1,2")
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            list(ingest.iter_trades(self.path))

    def test_depth_precision_side_and_partition(self):
        prefix = "binance,ETHUSDT,1704067200000001,"
        valid = prefix + "1704067200000001,true,bid,1,0"
        self.archive("incremental_book_L2", valid)
        event, = ingest.iter_changes(self.path)
        self.assertTrue(event["snapshot"])
        self.assertEqual(event["qty"], 0)
        cases = {
            "represented": prefix + "1704067200000001,false,ask,1,0.000000001",
            "int64": prefix + "1704067200000001,false,ask,92233720368.54775808,0",
            "side": prefix + "1704067200000001,false,buy,1,0",
            "partition": prefix + "1704153600000000,false,ask,1,0",
        }
        for error, row in cases.items():
            with self.subTest(error=error):
                self.archive("incremental_book_L2", valid, row)
                with self.assertRaisesRegex(ValueError, error):
                    list(ingest.iter_changes(self.path))

    def test_bad_header_and_crc(self):
        self.archive("trades")
        with self.assertRaisesRegex(ValueError, "header"):
            list(ingest.iter_changes(self.path))
        body = bytearray(self.path.read_bytes())
        body[-8] ^= 1
        self.path.write_bytes(body)
        with self.assertRaisesRegex(gzip.BadGzipFile, "CRC"):
            list(ingest.iter_trades(self.path))

    def test_two_interruptions_and_resume(self):
        data = b"abcdef"
        entry = dict(url="https://example.invalid", bytes=len(data),
                     sha256=hashlib.sha256(data).hexdigest())
        opener = Opener(Response(b"a"),
                        Response(b"bc", 206, **{"Content-Range": "bytes 1-5/6"}),
                        Response(b"def", 206, **{"Content-Range": "bytes 3-5/6"}))
        sleeps = []
        result = _candidate(self.path, entry, self.root, opener, delay=sleeps.append)
        self.assertEqual(sleeps, [1, 2])
        self.assertEqual(opener.ranges, [None, "bytes=1-", "bytes=3-"])
        self.assertEqual(result.read_bytes(), data)
        result.replace(self.path)
        self.assertEqual(_candidate(self.path, entry, self.root, Opener()), self.path)

    def test_range_validation_and_full_response_restart(self):
        part = self.path.with_suffix(".gz.part")
        part.write_bytes(b"xx")
        entry = dict(url="https://example.invalid", bytes=4)
        with self.assertRaisesRegex(ValueError, "Content-Range"):
            _transfer(part, entry, Opener(Response(b"cd", 206, **{"Content-Range": "bytes 1-3/4"})))
        self.assertEqual(part.read_bytes(), b"xx")
        _transfer(part, entry, Opener(Response(b"abcd")))
        self.assertEqual(part.read_bytes(), b"abcd")

    def test_changed_archive_and_corrupt_download_quarantined(self):
        self.path.write_bytes(b"old")
        entry = dict(url="https://example.invalid", bytes=3,
                     sha256=hashlib.sha256(b"new").hexdigest())
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _candidate(self.path, entry, self.root, Opener(Response(b"bad")))
        folder = self.root / "private/raw/pilot/quarantine"
        self.assertEqual(sorted(p.read_bytes() for p in folder.iterdir()), [b"bad", b"old"])
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()



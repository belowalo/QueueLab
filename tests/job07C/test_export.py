import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_targets import adapter, level
from queuelab.warsaw_targets import DAYS, KEY, STEP_NS, grid

SPEC = spec_from_file_location(
    "export_panel", Path(__file__).resolve().parents[2] / "research/07C/export_panel.py",
)
EXPORTER = module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)


class WarsawExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        EXPORTER.RUN_ROOT.mkdir(parents=True, exist_ok=True)

    def test_complete_export_is_deterministic_and_tables_join_one_to_one(self):
        def snapshots(day, times):
            t = grid(day).start
            state = dict(bids={100: level(10)}, asks={101: level(10)})
            changed = dict(bids={100: level(4)}, asks={101: level(10)})
            return adapter([(t-STEP_NS-1, state), (t+1, changed)])(day, times)

        with tempfile.TemporaryDirectory(dir=EXPORTER.RUN_ROOT) as temp, patch.object(
            EXPORTER, "ORDER_FILE", Path(temp) / "synthetic_source",
        ):
            EXPORTER.ORDER_FILE.write_bytes(b"synthetic fixture")
            with patch.object(EXPORTER, "ORDER_SHA256", EXPORTER.digest(EXPORTER.ORDER_FILE)):
                first, second = (Path(temp) / folder for folder in ("a", "b"))
                manifest = EXPORTER.export_panel(snapshots, first)
                self.assertEqual(manifest, EXPORTER.export_panel(snapshots, second))
                with self.assertRaises(FileExistsError):
                    EXPORTER.export_panel(snapshots, first)
                self.assertEqual(
                    json.loads((first / "manifest.json").read_text(encoding="utf-8")),
                    json.loads(json.dumps(manifest)),
                )
            with (first / "features.csv").open(encoding="utf-8", newline="") as f, \
                    (first / "labels.csv").open(encoding="utf-8", newline="") as label_file:
                features = csv.DictReader(f)
                labels = csv.DictReader(label_file)
                self.assertEqual(set(features.fieldnames) & set(labels.fieldnames), set(KEY))
                keys = set()
                for feature, label in zip(features, labels, strict=True):
                    key = tuple(feature[field] for field in KEY)
                    self.assertEqual(key, tuple(label[field] for field in KEY))
                    self.assertNotIn(key, keys)
                    keys.add(key)
            self.assertEqual(len(keys), 7200)
            for day, entry in manifest["per_day"].items():
                self.assertIn(day, DAYS)
                counts = entry["total"]
                self.assertEqual(counts["scheduled"], 1200)
                self.assertEqual(counts["known"], 1200)
                self.assertEqual(counts["loss"], 1)
                self.assertEqual(counts["no_loss"], 1199)
                self.assertEqual(counts["unknown"], 0)
            self.assertEqual(manifest["continuous_trading"], "provisional")

    def test_rejects_source_checksum_mismatch_before_replay(self):
        with tempfile.TemporaryDirectory(dir=EXPORTER.RUN_ROOT) as temp:
            root = Path(temp)
            order_file = root / "fake.h5"
            order_file.write_bytes(b"wrong")
            with patch.object(EXPORTER, "ORDER_FILE", order_file):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    EXPORTER.export_panel(None, root / "output")
            self.assertFalse((root / "output").exists())

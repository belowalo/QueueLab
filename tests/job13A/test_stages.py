"""13A generated-only integration checks against the unmodified 12D implementation."""
from pathlib import Path
from uuid import uuid4
from shutil import rmtree
from unittest.mock import patch
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/13A"))
import stages as api
from runtime import BASE, gate, check_pools


class IntegratedPrimary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = BASE / ("fixture-" + uuid4().hex[:16])
        cls.root.mkdir()
        cls.addClassCleanup(rmtree, cls.root)
        cls.opened = []
        original = gate.checked_read

        def record(path):
            if path.name == "labels.json":
                cls.opened.append((path.parent.name, gate.audit(cls.root)[0]["state"]))
            return original(path)

        cls.tap = patch.object(gate, "checked_read", record)
        cls.tap.start()
        cls.addClassCleanup(cls.tap.stop)
        cls.source = api.prepare(cls.root)
        cls.native, _ = api.fit_native(cls.root, cls.source)
        cls.frozen = api.fit(cls.root, cls.source)
        cls.release = api.predict(cls.root, cls.frozen)
        cls.directory = cls.root / api.CASE

    def test_01_serialized_pipelines_match_12a_by_key(self):
        rows = gate.decode(gate.checked_read(self.directory / "features.json"))
        forecasts = gate.decode(gate.checked_read(self.directory / "predictions.json"))
        data = [api.vector(api.Key(*r["key"]), r["values"][0]) for r in rows]
        original = self.native.predict(reversed(data))
        self.assertEqual(len(data), 7)
        for arm, native in zip(api.ARMS, ("count", "full"), strict=True):
            expected = {p.key: p.probability for p in original[native]["calibrated"]}
            held = {api.Key(*r["key"]): r["p"] for r in forecasts[arm]["rows"]}
            self.assertEqual(held.keys(), expected.keys())
            self.assertLessEqual(max(abs(held[k] - expected[k]) for k in held), 1e-15)
        self.assertNotEqual(forecasts["count"]["rows"], forecasts["order-aware"]["rows"])
        self.assertEqual(self.opened, [])
        self.assertTrue(all(n == 1 for _, n in check_pools()))

    def test_02_stage_receipt_and_probability_tampering_rejected_before_claim(self):
        with self.assertRaisesRegex(gate.GateError, "Stage pin mismatch"):
            api.score(self.root, "0" * 64)
        for path in (self.root / "fit.json", self.directory / "features.json",
                     self.directory / "predictions.json", self.directory / "models.json"):
            original = path.read_bytes()
            try:
                path.write_bytes(original + b" ")
                with self.assertRaises(gate.GateError):
                    api.score(self.root, self.release)
            finally:
                path.write_bytes(original)
        self.assertEqual(gate.audit(self.root), [])
        self.assertEqual(self.opened, [])

    def test_03_gate_rejects_repinned_unpaired_keys_and_lineage_change(self):
        path = self.directory / "predictions.json"
        manifest = self.directory / "release.json"
        raw, encoded = path.read_bytes(), manifest.read_bytes()
        for kind in ("key", "lineage"):
            payload = gate.decode(raw)
            if kind == "key":
                payload["count"]["rows"].pop()
            else:
                payload["count"]["model"] = payload["order-aware"]["model"]
            inventory = gate.decode(encoded)
            inventory["artifacts"][path.name] = gate.record(gate.encode(payload))
            try:
                path.write_bytes(gate.encode(payload))
                manifest.write_bytes(gate.encode(inventory))
                with self.assertRaisesRegex(gate.GateError, "Unpaired|lineage"):
                    gate.score(self.root, api.CASE, gate.digest(gate.encode(inventory)))
            finally:
                path.write_bytes(raw)
                manifest.write_bytes(encoded)
        self.assertFalse(gate.audit(self.root))
        self.assertEqual(self.opened, [])

    def test_04_score_and_replay_use_one_actual_label_read(self):
        parity_pin = api.score(self.root, self.release)
        report = api.pinned(self.root / "report.json", parity_pin)
        self.assertEqual(report["gate"]["keys"], 7)
        self.assertEqual(report["gate"]["days"], 2)
        self.assertLessEqual(report["absolute_gain_error"], 1e-15)
        self.assertGreater(report["gate"]["difference"], 0)
        self.assertIsNone(report["paired_12a"]["interval"])
        with self.assertRaisesRegex(gate.GateError, "already claimed"):
            api.score(self.root, self.release)
        self.assertEqual(self.opened, [(api.CASE, "claimed")])
        self.assertEqual(gate.audit(self.root)[0]["state"], "completed")


if __name__ == "__main__":
    unittest.main()

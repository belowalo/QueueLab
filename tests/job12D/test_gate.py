"""Generated cases only. Test workspaces are created below private/runs/12D."""

from contextlib import closing
from pathlib import Path
import os
import shutil
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid


HERE = Path(__file__).resolve().parents[2] / "research/12D"
sys.path.insert(0, str(HERE))
import gate
import fixture
sys.path.pop(0)


class GateTests(unittest.TestCase):
    def setUp(self):
        gate.BASE.mkdir(parents=True, exist_ok=True)
        self.root = gate.BASE / ("test-" + uuid.uuid4().hex[:18])
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        gate.init(self.root)
        self.case = "case"
        self.pin = fixture.make(self.root, self.case, 5)
        self.folder = self.root / self.case

    def modify(self, name, change):
        """Simulate a producer error even if an operator re-pins a faulty manifest."""
        path = self.folder / name
        obj = gate.decode(path.read_bytes())
        change(obj)
        raw = gate.encode(obj)
        path.write_bytes(raw)
        manifest = self.folder / "release.json"
        release = gate.decode(manifest.read_bytes())
        release["artifacts"][name] = gate.record(raw)
        manifest.write_bytes(gate.encode(release))
        self.pin = gate.digest(manifest.read_bytes())

    def run_score(self):
        return gate.score(self.root, self.case, self.pin)

    def command(self):
        return [sys.executable, "-B", str(HERE / "fixture.py"), "score", self.root.name,
                "--case", self.case, "--digest", self.pin]

    def test_all_studies_one_claim_each_and_replay_denied_across_processes(self):
        for study in range(1, 6):
            self.case = f"study-{study}"
            self.pin = fixture.make(self.root, self.case, study)
            receipt = self.run_score()
            self.assertEqual(receipt["keys"], 7)
            self.assertAlmostEqual(receipt["difference"], -0.2 if study == 3 else 0.2)
        self.assertEqual(len(gate.audit(self.root)), 5)
        replay = subprocess.run(self.command(), capture_output=True, timeout=30)
        self.assertEqual(replay.returncode, 2)
        self.assertIn(b"already claimed", replay.stderr)
        with self.assertRaises(FileExistsError):
            gate.init(self.root)

    def test_alternate_case_does_not_replenish_slot(self):
        self.run_score()
        alternate = fixture.make(self.root, "renamed", 5)
        with self.assertRaisesRegex(gate.GateError, "already claimed"):
            gate.score(self.root, "renamed", alternate)

    def test_copied_release_cannot_use_another_ledger(self):
        other = self.root / "other"
        other.mkdir()
        gate.init(other)
        shutil.copytree(self.folder, other / self.case)
        with self.assertRaisesRegex(gate.GateError, "another ledger"):
            gate.score(other, self.case, self.pin)
        self.assertEqual(gate.audit(other), [])

    def test_source_view_filters_arms_and_blocks_cross_study_and_future(self):
        def view(study, role, arm):
            return gate.source_view(self.root, self.case, self.pin, study, role, arm)
        single = view(5, "train", "pekao")
        self.assertEqual({row["key"][0] for row in single}, {gate.SOURCES[0]})
        self.assertEqual(len(single), len(view(5, "train", "size-matched")))
        self.assertEqual(len(view(5, "train", "four")), 4 * len(single))
        for request in ((1, "train", "count"), (5, "holdout", "four"), (3, "train", "clean"),
                        (4, "tune", "scratch-5pct"), (True, "train", "count")):
            with self.assertRaises(gate.GateError):
                view(*request)
        self.run_score()
        with self.assertRaisesRegex(gate.GateError, "closed"):
            view(5, "train", "four")

    def test_controlled_digest_is_mandatory(self):
        with self.assertRaisesRegex(gate.GateError, "Release digest mismatch"):
            gate.score(self.root, self.case, "0" * 64)
        self.modify("plan.json", lambda plan: plan.update(production_access=True))
        with self.assertRaisesRegex(gate.GateError, "Plan mismatch"):
            self.run_score()

    def test_tamper_all_non_label_inputs_before_claim(self):
        for name in sorted(gate.files_for(5) - {"labels.json"}):
            path = self.folder / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(gate.GateError, "Digest or length"):
                self.run_score()
            path.write_bytes(original)
        self.assertEqual(gate.audit(self.root), [])

    def test_cross_role_input_and_future_fit(self):
        self.modify("train.json", lambda part: part.update(study=4))
        with self.assertRaisesRegex(gate.GateError, "Cross-study"):
            self.run_score()
        self.modify("train.json", lambda part: part.update(study=5, role="calibrate"))
        with self.assertRaisesRegex(gate.GateError, "Cross-study"):
            self.run_score()
        self.modify("train.json", lambda part: part.update(role="train"))
        self.modify("models.json", lambda models: models["four"]["dependencies"].update(train="0" * 64))
        with self.assertRaisesRegex(gate.GateError, "Model fit scope"):
            self.run_score()

    def test_study_three_only_imports_frozen_clean_count(self):
        self.case = "delay"
        self.folder = self.root / self.case
        self.pin = fixture.make(self.root, self.case, 3)
        self.modify("upstream.json", lambda data: data["model"].update(study=4))
        with self.assertRaisesRegex(gate.GateError, "frozen Study 2"):
            self.run_score()

    def test_coverage_keys_and_prefix(self):
        self.modify("coverage.json", lambda rows: rows[0].update(reason="gap"))
        with self.assertRaisesRegex(gate.GateError, "floor"):
            self.run_score()
        self.modify("coverage.json", lambda rows: rows[0].update(reason=None))
        self.modify("features.json", lambda rows: rows[0].update(last_event_ns=rows[0]["key"][2]))
        with self.assertRaisesRegex(gate.GateError, "strictly-prior"):
            self.run_score()

    def test_lineage_duplicate_shifted_and_missing_probabilities(self):
        def edit(change):
            self.modify("predictions.json", lambda pred: change(pred["four"]))
        edit(lambda arm: arm["rows"].append(arm["rows"][0]))
        with self.assertRaisesRegex(gate.GateError, "duplicate"):
            self.run_score()
        edit(lambda arm: arm["rows"].pop())
        edit(lambda arm: arm.update(scenario="pekao"))
        with self.assertRaisesRegex(gate.GateError, "lineage"):
            self.run_score()
        edit(lambda arm: arm.update(scenario="four"))
        edit(lambda arm: arm["rows"].pop())
        with self.assertRaisesRegex(gate.GateError, "Unpaired"):
            self.run_score()
        self.assertEqual(gate.audit(self.root), [])

    def test_traversal_aliases_and_duplicate_json(self):
        for name in ("../case", "..", "/case", "a/b", "a\\b", "E:case", "case:alternate", "CASE", "case."):
            with self.assertRaises(gate.GateError):
                gate.score(self.root, name, self.pin)
        with self.assertRaisesRegex(gate.GateError, "Duplicate JSON"):
            gate.decode(b'{"study":5,"study":4}\n')
        self.modify("plan.json", lambda plan: plan.update(scope="../sealed"))
        with self.assertRaises(gate.GateError):
            self.run_score()

    def test_hardlinked_artifact_rejected(self):
        path = self.folder / "models.json"
        os.link(path, self.folder / "linked-model.json")
        with self.assertRaisesRegex(gate.GateError, "regular artifact"):
            self.run_score()

    def test_untrusted_inventory_never_resolves_arbitrary_paths(self):
        manifest = self.folder / "release.json"
        obj = gate.decode(manifest.read_bytes())
        obj["artifacts"]["../secret.json"] = obj["artifacts"].pop("labels.json")
        manifest.write_bytes(gate.encode(obj))
        with self.assertRaisesRegex(gate.GateError, "inventory"):
            gate.score(self.root, self.case, gate.digest(manifest.read_bytes()))

    def test_crash_after_commit_before_labels_burns_study(self):
        code = (
            "import os,sys;sys.path.insert(0,sys.argv[1]);import gate;"
            "gate.score(gate.BASE/sys.argv[2],'case',sys.argv[3],after_claim=lambda:os._exit(73))"
        )
        child = subprocess.run([sys.executable, "-B", "-c", code, str(HERE), self.root.name, self.pin],
                               capture_output=True, timeout=30)
        self.assertEqual(child.returncode, 73, child.stderr)
        self.assertEqual(gate.audit(self.root)[0]["state"], "claimed")
        with self.assertRaisesRegex(gate.GateError, "already claimed"):
            self.run_score()

    def test_label_tamper_consumes_attempt_and_never_imputes(self):
        path = self.folder / "labels.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(gate.GateError, "labels.json"):
            self.run_score()
        path.write_bytes(original)
        with self.assertRaisesRegex(gate.GateError, "already claimed"):
            self.run_score()
        self.assertEqual(gate.audit(self.root)[0]["state"], "claimed")

    def test_label_open_follows_durable_claim_and_counts_once(self):
        observed = []
        original = gate.checked_read
        def observe(path):
            if path.name == "labels.json":
                observed.append(gate.audit(self.root)[0]["state"])
            return original(path)
        with patch.object(gate, "checked_read", observe):
            self.run_score()
            with self.assertRaises(gate.GateError):
                self.run_score()
        self.assertEqual(observed, ["claimed"])

    def test_concurrent_processes_exactly_one_result(self):
        children = [subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        evidence = [(child, child.communicate(timeout=45)) for child in children]
        self.assertEqual(sorted(child.returncode for child, _ in evidence), [0, 2], evidence)
        self.assertEqual(sum(b"already claimed" in stderr for _, (_, stderr) in evidence), 1)
        self.assertEqual([event["state"] for event in gate.audit(self.root)], ["completed"])

    def test_no_ledger_recreation_or_record_overwrite(self):
        self.run_score()
        with closing(gate.connect(self.root)) as db:
            for statement in ("DELETE FROM claim", "UPDATE result SET receipt='{}'", "DELETE FROM identity"):
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(statement)
        (self.root / gate.DB).rename(self.root / "ledger-preserved")
        with self.assertRaisesRegex(gate.GateError, "Ledger missing"):
            self.run_score()
        self.assertFalse((self.root / gate.DB).exists())


if __name__ == "__main__":
    unittest.main()

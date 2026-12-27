"""Generated integration checks. No target-file reads."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import json

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/18A"))
import joint as j


class TestJoint(unittest.TestCase):
    def test_wrong_owner_or_duplicate_rejected(self):
        data=j.a.sample(j.g.Split(),1,4)[0]
        wrong=data[0].key._replace(instrument=j.g.TARGET)
        from dataclasses import replace
        with self.assertRaises(j.g.GateError):
            j.coords([replace(data[0],key=wrong)])
        with self.assertRaises(j.g.GateError):
            j.coords([*data,data[-1]])

    def test_source_only_feature_ownership(self):
        with patch.object(j.seq,"training",side_effect=AssertionError("Unrelated fixture")), \
             patch.object(j.gen,"generated_forecasts",side_effect=AssertionError("Placeholder")):
            pair,spec,models=j.train_source(j.g.Split())
        self.assertEqual(len(models),3)
        self.assertEqual(spec["roles"][0][1],480)
        for seed,record in spec["sequence"].items():
            self.assertEqual(len(record["selected"]),24)
            self.assertEqual(record["audit"]["forward_shapes_checked"],512)
            self.assertTrue(record["audit"]["paired_initialization_verified"])

    def test_wrong_bundle_rejected(self):
        j.b.BASE=j.BASE/"source"
        with self.assertRaisesRegex(j.g.GateError,"pin mismatch"):
            j.b.load_predictions("0"*64)

    def test_group_ownership_and_endpoint_pins(self):
        root=j.BASE/"sealed"
        release=j.g.decode((root/"release.json").read_bytes())
        report=j.g.decode((root/"evidence.json").read_bytes())
        self.assertEqual(report["release"],j.g.digest(j.g.encode(release)))
        for group,owner,width in (("primary","17A/verified",4),("transfer","17B/trial",2)):
            prior=ROOT/"private/runs"/owner
            name=j.gate.filename(group,0)
            def ref(folder):
                manifest=j.g.decode((folder/"release.json").read_bytes())
                return next(row for row in manifest["shards"] if row["name"]==name)
            self.assertEqual(ref(prior)["label"],ref(root)["label"])
            self.assertEqual(ref(prior)["keys"],ref(root)["keys"])
            def read(folder):
                data=(folder/"forecasts"/name).read_bytes()
                self.assertEqual(j.g.record(data),ref(folder)["forecast"])
                return j.g.decode(data)["rows"]
            left,right=read(prior),read(root)
            self.assertEqual([tuple(k) for k,*_ in right],list(j.gen.roster(j.g.Split(),group,0)))
            self.assertEqual(len(right),1200)
            for previous,actual in zip(left,right,strict=True):
                self.assertEqual(previous[:4],actual[:4])
                self.assertEqual(previous[4][:width],actual[4][:width])
        self.assertEqual(report["oracle"]["3"]["paired"],1198)
        self.assertEqual(report["oracle"]["4"]["paired"],1200)

    def test_committed_replay_rejected(self):
        root=j.BASE/"sealed"
        report=json.loads((root/"evidence.json").read_bytes())
        self.assertEqual(report["reads"],{"primary":1,"transfer":1})
        self.assertEqual([r["state"] for r in j.g.audit(root)],["completed","completed"])
        with patch.object(j.gate,"protected_join",side_effect=AssertionError("Second read")):
            with self.assertRaisesRegex(j.g.GateError,"spent"):
                j.gate.score(root,report["release"])

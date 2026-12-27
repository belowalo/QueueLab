"""Regression checks on the sealed fictional receipt. No label files opened."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/17A"))
import connect as a


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.root=a.BASE/"verified"
        self.data=a.g.decode((self.root/"release.json").read_bytes())
        self.keys=a.gen.roster(a.g.Split(),"primary",0)
        self.payload=a.gate.open_pinned(self.root/"forecasts"/a.gate.filename("primary",0),
                                        self.data["shards"][0]["forecast"])

    def test_grid_and_mask(self):
        rows=a.gate.check_forecast(self.payload,"primary",0,self.keys,self.data["fit"])
        self.assertEqual(len(rows),1200)
        self.assertEqual([i for i,row in enumerate(rows) if row[4][3] is None],[0,1])
        self.assertTrue(all(row[4][0]!=row[4][3] for row in rows[2:]))

    def test_permuted_row_fails(self):
        self.payload["rows"].reverse()
        with self.assertRaises(a.g.GateError):
            a.gate.check_forecast(self.payload,"primary",0,self.keys,self.data["fit"])

    def test_replay_denied_without_label_access(self):
        with patch.object(a.gate,"protected_join",side_effect=AssertionError("Unexpected join")):
            with self.assertRaisesRegex(a.g.GateError,"spent"):
                a.gate.score(self.root,a.g.digest(a.g.encode(self.data)))

    def test_receipt_parity(self):
        oracle=a.g.decode((self.root/"oracle.json").read_bytes())
        receipt=a.g.audit(self.root)[0]["receipt"]["dates"][0]["contrasts"]
        for arm,entry in oracle.items():
            self.assertEqual(entry["paired"],receipt[arm]["paired"])
            for field in ("gain","left_brier","right_brier"):
                self.assertAlmostEqual(entry[field],receipt[arm][field],delta=1e-12)

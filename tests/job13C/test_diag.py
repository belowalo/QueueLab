from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/13C"))
import diagnose as d


class Diagnostics(unittest.TestCase):
    def test_fixed_bins(self):
        r=d.reliability([0,1,1,0],[0,.1,1,.9])
        self.assertEqual([b["n"] for b in r["bins"]],[1,1,0,0,0,0,0,0,0,2])
        self.assertAlmostEqual(r["ece"],.45)
        self.assertAlmostEqual(r["brier"],.405)
        self.assertIsNone(r["bins"][2]["observed"])
        with self.assertRaises(ValueError):
            d.reliability([1],[float("nan")])

    def test_held_outcomes_and_future_spreads(self):
        spreads={(day,0):i+1 for i,day in enumerate(d.DAYS)}
        keys=[(day,0,"ask") for day in d.HELD]
        forecasts={key:dict(constant=.1,aggregate=.2,aggregate_with_count=.3,order_aware=.4) for key in keys}
        def run(y):
            return d.score("baseline",{"fixed":forecasts},spreads,dict.fromkeys(keys,y))["folds"][d.HELD[0]]
        before=run(0)
        spreads[d.HELD[0],0]=999
        after=run(1)
        self.assertEqual(before["threshold"],2)
        self.assertEqual(after["threshold"],2)
        for fold in (before,after):
            self.assertEqual(fold["regimes"]["wide"]["metrics"]["fixed"]["constant"]["gap"],.1-fold["regimes"]["wide"]["positives"])
        with self.assertRaises(ValueError):
            d.threshold(spreads,d.DAYS,d.HELD[0])

    def test_key_failures(self):
        row=dict(day="x",t_ns="1",side="bid")
        for rows in ([],[row,row]):
            with self.assertRaises(ValueError):
                d.indexed(rows,{("x",1,"bid")})

    def test_omit(self):
        self.assertEqual(d.sensitivity(dict(a=1,b=2,c=3))["omit"]["b"],2)
        self.assertIsNone(d.sensitivity(dict(a=1,b=None,c=3)))

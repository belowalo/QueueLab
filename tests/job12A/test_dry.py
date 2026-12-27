import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/12A"))
import dry_run
from fixtures import fixture_design, partitions
from ladder import fit_ladder
from scoring import PRIMARY,score_pair

class TestDry(unittest.TestCase):
    def test_integration(self):
        d=fixture_design(12)
        b=partitions(d)
        args=[b[k] for k in ("train","tune","calibrate")]
        m=fit_ladder(d,*args)
        h=b["holdout"]
        p=m.predict(h.features)
        self.assertEqual(p,fit_ladder(d,*args).predict(reversed(h.features)))
        self.assertNotEqual(p,m.predict(partitions(d,held_shift=3)["holdout"].features))
        with self.assertRaises(ValueError):
            m.predict(b["train"].features)
        a,c=[[r for r in p if r.stream==s] for s in PRIMARY]
        with self.assertRaises(ValueError):
            score_pair(d,h.outcomes,a[:-1],c)
        gain=score_pair(d,h.outcomes,a,c)["equal_date_brier_gain"]
        self.assertGreater(gain,0)
        self.assertEqual(gain,-score_pair(d,h.outcomes,c,a)["equal_date_brier_gain"])
        self.assertGreater(m.timings["forest_fits"]["wall_seconds"],0)

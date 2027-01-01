import csv,json,statistics,unittest
from pathlib import Path

class Transfer(unittest.TestCase):
    def test_summary(self):
        root=Path(__file__).parent/"transfer"
        with (root/"worlds.csv").open(encoding="utf8",newline="") as stream:
            rows=list(csv.DictReader(stream))
        result=json.loads((root/"results.js").read_text().split("=",1)[1].strip().rstrip(";"))
        self.assertEqual(len(rows),300)
        self.assertEqual(set(result),{"Aligned","Diversity","Adverse"})
        for name,entry in result.items():
            group=[r for r in rows if r["regime"]==name]
            self.assertEqual([int(r["seed"]) for r in group],list(range(36000,36100)))
            arms=[[float(r[k]) for r in group] for k in ("single","matched","full")]
            for series,v in zip(arms,entry["scores"],strict=True):
                self.assertTrue(all(0<=x<=1 for x in series))
                self.assertAlmostEqual(statistics.mean(series),v)
            for (i,j),(m,l,h) in zip([(0,1),(0,2),(1,2)],entry["effects"],strict=True):
                d=[a-b for a,b in zip(arms[i],arms[j])]
                self.assertAlmostEqual(m,statistics.mean(d))
                width=1.9842169515*statistics.stdev(d)/10
                self.assertAlmostEqual(l,m-width)
                self.assertAlmostEqual(h,m+width)

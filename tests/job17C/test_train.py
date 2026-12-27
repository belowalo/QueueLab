from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/17C"))
import train as t


class TrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = t.g.gate.Split()
        cls.data = t.training(cls.split)
        cls.models,cls.scaler,cls.cost,cls.members = t.paired_fit(cls.data,17)

    def test_labels_budget_and_paired_future_isolation(self):
        keys,x,y = self.data
        subset = t.membership(keys,17)
        self.assertEqual([len(subset[q]) for q in (5,25,100)],[288,1440,5760])
        changed = y.copy()
        changed[subset[5]] = y[subset[5]]
        changed[list(set(range(len(y)))-set(subset[5]))] ^= 1
        models, scaler, log, _ = t.paired_fit((keys,x,changed),17)
        self.assertEqual(log["allocated_parameters_hash"],self.cost["allocated_parameters_hash"])
        self.assertEqual(log["batch_hash"],self.cost["batch_hash"])
        self.assertEqual([log["stages"][phase]["updates"] for phase in ("scratch","masked","fine_tune")],
                         [256,128,128])

    def test_future_tokens_and_boundaries(self):
        keys = t.g.roster(self.split,"primary",0)[:120]
        x = t.g.matrix(t.np.random.default_rng(19),120)
        mask = [None]*120
        fits = {s:(self.models,self.scaler) for s in t.a.SEEDS}
        before = t.predict_slot(fits,keys,x,mask)
        x[80:] += 500
        after = t.predict_slot(fits,keys,x,mask)
        self.assertEqual(before[:80],after[:80])
        self.assertNotEqual(before[80:],after[80:])
        mask[40:42] = ["reset","reset"]
        reset = t.predict_slot(fits,keys,x,mask)
        x[:40] -= 1000
        self.assertEqual(reset[42:],t.predict_slot(fits,keys,x,mask)[42:])
        self.assertEqual(reset[40],[None]*6)

    def test_formal_order_and_key_parity(self):
        self.assertEqual(len(t.g.ARMS["primary"]),10)
        for slot in range(60):
            keys = t.g.roster(self.split,"primary",slot)
            self.assertEqual([k[1:] for k in keys[:120]],
                             [k[1:] for k in t.a.fixture_design(60).roster("holdout")[slot*120:(slot+1)*120]])

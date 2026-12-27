from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/18C"))
from probe import np,pd,compare,align,old


class Controls(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(compare(np.array([1e-12]),np.zeros(1),np.zeros(1))["failures"],0)
        self.assertEqual(compare(np.array([np.nextafter(1e-12,1.)]),np.zeros(1),np.zeros(1))["failures"],1)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            compare(np.array([np.nan]),np.zeros(1),np.zeros(1))

    def test_alignment(self):
        x=pd.DataFrame([["a",1,"ask",.1],["a",1,"bid",.2]],columns=[*old.KEY,"prediction"])
        keys=x.set_index(list(old.KEY)).index
        self.assertEqual(align(x.iloc[::-1],keys).prediction.tolist(),[.1,.2])
        for bad in (x.iloc[:1],pd.concat([x,x])):
            with self.assertRaises(ValueError):
                align(bad,keys)

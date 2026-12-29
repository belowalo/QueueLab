import unittest
from paired import daily, interval, percentile


class PairedTests(unittest.TestCase):
    def test_alignment_and_weight(self):
        a,b,c = [(i,0,"bid") for i in (1,2,3)]
        d = (1,0,"ask")
        truth = {a:1,b:0,c:None,d:1}
        left = {a:0,b:0,c:1,d:0}
        right = {b:1,d:1,a:1}
        counts, slots = daily([1,2,3,4], truth, left, right)
        self.assertEqual(counts,[2,1,0,0])
        self.assertEqual(slots,[1,-1,None,None])
        self.assertEqual(interval(slots,2,100)[0],0)
        self.assertEqual(daily([1,2,3,4],truth,left,right,2)[1],[1,None,None,None])

    def test_wrap_and_missing(self):
        self.assertEqual(interval([1,None,None,1],2,100), (1,1,1,1))
        self.assertGreater(1,0)
        self.assertEqual(interval([1,2,None,4],4,20), (7/3,7/3,7/3,0))
        self.assertEqual(percentile([0,1],0.25),0.25)

    def test_rejections(self):
        k=(1,0,"ask")
        for args in [([1],{}, {k:0},{}),([1,1],{},{},{}),([1],{k:1},{k:float("nan")},{})]:
            with self.assertRaises(ValueError):
                daily(*args)
        with self.assertRaises(ValueError):
            interval([None]*5)

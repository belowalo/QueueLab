import unittest
from replay import fit, observe, paired, snapshot


class Replay(unittest.TestCase):
    def test_boundaries(self):
        tape = [(0, 100, 1, 50), (1, 100, 2, 50), (30, 101, 3, 10),
                (45, 100, 1, 0), (60, 100, 1, 90)]
        self.assertEqual(observe(tape), (.5, 1))
        self.assertEqual(snapshot(tape, 30), {100: [50, 50]})

    def test_same_label(self):
        tape = [(0, 100, 1, 50), (1, 100, 2, 50), (29.9, 100, 1, 80),
                (29.9, 100, 2, 20), (45, 100, 2, 0)]
        self.assertEqual(observe(tape, .1), (.5, 0))
        self.assertEqual(observe(tape), (.8, 0))
        self.assertEqual(paired(tape, {.5: .5, .8: .25}, .75), (.5625, .0625, .25))

    def test_fit(self):
        self.assertEqual(fit([(.8, 0), (.8, 0)]), {.8: .25})

    def test_replenishment(self):
        self.assertEqual(observe([(0, 100, 1, 80), (35, 100, 1, 0),
                                  (59, 100, 2, 70)]), (1, 0))

import unittest
from pathlib import Path
import lab


class Dashboard(unittest.TestCase):
    def test_asset(self):
        self.assertEqual(Path('sample.js').read_bytes(), lab.export().encode())

    def test_pairs(self):
        rows = lab.scores()
        self.assertEqual([r[0] for r in rows], list(range(300, 400)))
        self.assertTrue(all(0 <= p <= 1 for row in rows for p in row[2:]))
        self.assertTrue(any(r[4] != r[5] for r in rows))

    def test_prefix(self):
        tape = [(0, 100, 1, 10), (30, 101, 2, 20), (60, 100, 1, 0)]
        self.assertEqual(lab.observe(tape), (1, 0))

import runpy
import unittest


class Evidence(unittest.TestCase):
    def test_receipt(self):
        module = runpy.run_path("research/17D/audit.py")
        self.assertEqual(module["build"](), (module["OUT"] / "evidence.md").read_bytes())

    def test_bad_difference(self):
        module = runpy.run_path("research/17D/audit.py")
        with self.assertRaises(ValueError):
            module["same"](0.01, -0.01)

    def test_nonfinite(self):
        module = runpy.run_path("research/17D/audit.py")
        with self.assertRaises(ValueError):
            module["same"](float("nan"), 0)


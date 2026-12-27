import unittest
from datetime import date, timedelta
from check import check


def fixture():
    days = [date(2017, 1, 1) + timedelta(days=i) for i in range(365)]
    exceptions = {6, 104, 107, 121, 123, 166, 227, 305, 359, 360}
    return {"production_access": False, "sessions": [
        {"session": d.isoformat(), "actual_phase_or_feed_eligible": None}
        for i, d in enumerate(days, 1) if d.weekday() < 5 and i not in exceptions]}


class Tests(unittest.TestCase):
    def test_totals(self):
        self.assertEqual(check(fixture())["session_count"], 250)

    def test_equal_count_wrong_friday(self):
        sample = fixture()
        next(r for r in sample["sessions"] if r["session"] == "2017-04-13")["session"] = "2017-04-14"
        with self.assertRaisesRegex(ValueError, "same counts"):
            check(sample)

    def test_dropped_session(self):
        sample = fixture()
        sample["sessions"].pop()
        with self.assertRaisesRegex(ValueError, "monthly"):
            check(sample)

    def test_no_live_or_phase(self):
        sample = fixture()
        sample["sessions"][0]["actual_phase_or_feed_eligible"] = True
        with self.assertRaisesRegex(ValueError, "eligibility"):
            check(sample)
        with self.assertRaisesRegex(ValueError, "disabled"):
            check({"production_access": True})

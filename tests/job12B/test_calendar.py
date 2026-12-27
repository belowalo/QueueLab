import unittest
from datetime import date, time, timedelta
import json
import candidate_calendar as cal


class CalendarTest(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(cal.PLAN.read_bytes())
        self.result = cal.build(self.plan, "test")
        self.rows = self.result["sessions"]

    def test_dates(self):
        self.assertEqual(len(self.rows), 250)
        self.assertEqual([r["session"] for r in self.rows[:6]],
                         self.plan["development_excluded"])
        days = {r["session"] for r in self.rows}
        self.assertFalse(days.intersection(cal.WEEKDAY_CLOSURES))
        self.assertTrue({"2017-04-13", "2017-04-18", "2017-05-02", "2017-08-14"} <= days)
        self.assertTrue(all(date.fromisoformat(d).weekday() < 5 for d in days))

    def test_slots(self):
        study = [r for r in self.rows if r["draft_slot"]]
        self.assertEqual([r["draft_slot"] for r in study], list(range(1, 152)))
        self.assertEqual([r["draft_slot"] for r in study if r["draft_role"] == "purge"], [49,70,91])
        self.assertEqual([r["transfer_parallel_slot"] for r in study if r["transfer_parallel_slot"]],
                         list(range(92, 152)))
        self.assertEqual([study[i-1]["session"] for i in [1,48,50,69,71,90,92,151]],
                         ["2017-01-11","2017-03-17","2017-03-21","2017-04-19",
                          "2017-04-21","2017-05-22","2017-05-24","2017-08-17"])
        self.assertTrue(all(x["schedule_allows_minimum"] for x in self.result["feasibility"].values()))
        self.assertFalse(self.result["production_access"])
        self.assertTrue(all(r["actual_phase_or_feed_eligible"] is None for r in self.rows))

    def test_dst(self):
        zone = cal.ZoneInfo(cal.ZONE)
        for transition in (cal.SPRING, cal.AUTUMN):
            for instant in (transition - timedelta(seconds=1), transition):
                self.assertEqual(instant.astimezone(zone).utcoffset().total_seconds(),
                                 cal.statutory_offset_seconds(instant))
        offsets = {r["session"]:r["utc_offset_seconds"] for r in self.rows}
        self.assertEqual([offsets[d] for d in ("2017-03-24","2017-03-27","2017-10-27","2017-10-30")],
                         [3600,7200,7200,3600])

    def test_cutoffs(self):
        self.assertEqual(self.result["side_keys_per_candidate_session"],1200)
        for row in self.rows:
            start = row["first_start_utc_ns"]
            self.assertEqual(start-row["first_lookback_utc_ns"],30*cal.NS)
            self.assertEqual(row["last_start_utc_ns"]-start,599*30*cal.NS)
            self.assertEqual(row["last_endpoint_utc_ns"]-start,18000*cal.NS)
            self.assertEqual(start-row["scheduled_open_utc_ns"],3600*cal.NS)
            self.assertEqual(row["scheduled_close_utc_ns"]-row["last_endpoint_utc_ns"],6600*cal.NS)

    def test_short_sessions_do_not_shift(self):
        exceptions = {date.fromisoformat(r["session"]):(time(9),time(14,59,59)) for r in self.rows[6:11]}
        result = cal.build(self.plan,"fixture",exceptions)
        self.assertFalse(result["feasibility"]["train"]["schedule_allows_minimum"])
        self.assertEqual(result["sessions"][97]["draft_slot"],92)
        self.assertEqual(result["sessions"][97]["session"],self.rows[97]["session"])

    def test_reject_live_or_overlapping(self):
        self.plan["production_access"] = True
        with self.assertRaises(ValueError):
            cal.build(self.plan, "fixture")
        self.plan["production_access"] = False
        self.plan["primary_blocks"][1]["first"] = 48
        with self.assertRaises(ValueError):
            cal.build(self.plan, "fixture")

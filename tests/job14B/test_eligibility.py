"""Generated clock, state, gap and endpoint cases."""
from dataclasses import replace
from datetime import date, time
import unittest
from eligibility import NS, STEP, GAP, State, sample, gaps, intersects, ledger, summarize, utc_ns


class Checks(unittest.TestCase):
    def setUp(self):
        self.f = sample()
        self.t = utc_ns(self.f.day, time(10))

    def first(self, **changes):
        return next(ledger(replace(self.f, **changes)))

    def test_warsaw(self):
        for day, hours in [(date(2032,1,12),1),(date(2032,7,12),2)]:
            self.assertEqual(utc_ns(day,time(10)) % (86400*NS), (10-hours)*3600*NS)
        rows = list(ledger(self.f))
        self.assertEqual(len(rows),1200)
        self.assertEqual(rows[-1]["t_ns"]+STEP,utc_ns(self.f.day,time(15)))
        self.assertEqual(rows[0]["source_age_ns"],STEP)

    def test_gap_boundaries(self):
        self.assertEqual(gaps([0,0,GAP]), ())
        self.assertEqual(gaps([0,GAP+1]), ((0,GAP+1),))
        self.assertFalse(intersects([(0,5),(10,20)],5,10))
        self.assertTrue(intersects([(0,6)],5,10))
        self.assertTrue(intersects([(9,20)],5,10))
        with self.assertRaises(ValueError):
            gaps([1,0])
        with self.assertRaises(ValueError):
            gaps([1.0])

    def test_actual_silence(self):
        for n, expected in ((5,False),(6,True)):
            records = self.f.orders[:5]+self.f.orders[5+n:]
            rows = list(ledger(replace(self.f,orders=records)))
            self.assertEqual(any("silence" in row["clean_reasons"] for row in rows),expected)

    def test_uncertainty(self):
        self.assertTrue(self.first()["phase_unverified"])
        self.assertTrue(self.first()["paired"])
        self.assertFalse(next(ledger(self.f,strict_phase=True))["paired"])
        self.assertTrue(next(ledger(replace(self.f,phase_known=True),strict_phase=True))["paired"])
        self.assertIn("off_phase",self.first(off_phase=((self.t,self.t+1),))["clean_reasons"])
        self.assertTrue(self.first(off_phase=((self.t+STEP,self.t+STEP+1),))["paired"])
        self.assertTrue(self.first(off_phase=((self.t-STEP-1,self.t-STEP),))["paired"])

    def test_verified_brackets(self):
        self.assertIn("missing_bracket",self.first(orders=())["clean_reasons"])
        self.assertIn("missing_bracket",self.first(orders=self.f.orders[2:])["clean_reasons"])
        self.assertIn("missing_bracket",self.first(orders=self.f.orders[:-2])["clean_reasons"])
        self.assertTrue(self.first(orders=self.f.orders[:-1])["paired"])
        self.assertIn("missing_bounds",self.first(bounds=None)["clean_reasons"])
        self.assertIn("unverified_clock",self.first(clock_verified=False)["clean_reasons"])
        self.assertIn("unscheduled",self.first(scheduled=False)["clean_reasons"])
        self.assertTrue(self.first(hours=(time(9,59,30),time(15)))["paired"])
        self.assertIn("short_session",self.first(hours=(time(9),time(14,59,59)))["clean_reasons"])

    def test_reset_ties(self):
        for instant, excluded in [(self.t-STEP-1,False),(self.t-STEP,True),
                                   (self.t,True),(self.t+STEP-1,True),(self.t+STEP,False)]:
            events = tuple(sorted((*self.f.orders,State(instant,reset=True),State(instant)),
                                  key=lambda e:e.ns))
            result = self.first(orders=events)
            self.assertEqual("epoch_break" in result["clean_reasons"],excluded)
            self.assertEqual(result["loss"] is None,excluded)

    def test_original_price_recovery_ties(self):
        def score(*extra):
            records = tuple(sorted((*self.f.orders,*extra),key=lambda e:e.ns))
            return self.first(orders=records)
        self.assertEqual(score(State(self.t,bids=((100,5),)))["loss"],1)
        self.assertEqual(score(State(self.t,bids=((100,6),)))["loss"],0)
        self.assertEqual(score(State(self.t+STEP,bids=()))["loss"],0)
        self.assertEqual(score(State(self.t,bids=()),State(self.t+1))["loss"],0)
        self.assertEqual(score(State(self.t,bids=()))["loss"],1)
        moved = score(State(self.t,bids=((101,8),)))
        self.assertTrue(moved["better"])
        self.assertEqual(moved["loss"],1)
        self.assertIsNone(score(State(self.t,valid=False))["loss"])
        self.assertIsNone(score(State(self.t,bids=((111,8),)))["loss"])

    def test_missing_start_side(self):
        book = self.f.orders[:2]+(State(self.t-STEP,bids=()),)+self.f.orders[3:]
        rows = iter(ledger(replace(self.f,orders=book)))
        self.assertIsNone(next(rows)["loss"])
        self.assertEqual(next(rows)["loss"],0)

    def test_delay_separately_masked(self):
        issue = ((self.t-STEP-NS,self.t-STEP),)
        fixture = replace(self.f,off_phase=issue)
        clean = next(ledger(fixture))
        shifted = next(ledger(fixture,lag_ns=NS))
        self.assertEqual(shifted["loss"],clean["loss"])
        self.assertTrue(clean["paired"])
        self.assertFalse(shifted["paired"])
        self.assertEqual(shifted["input_reasons"],["off_phase"])

    def test_no_backfill(self):
        for length, count in ((60,1080),(61,1078)):
            fixture = replace(self.f,off_phase=((self.t-STEP,self.t+(length-1)*STEP),))
            summary = summarize(ledger(fixture),fixture.day)
            self.assertEqual(summary["paired"],count)
            self.assertEqual(summary["draft_floor_met"],count>=1080)
            self.assertFalse(summary["production_access"])
        rows = list(ledger(self.f))
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+rows[:1],self.f.day)

    def test_inconsistent_ledger(self):
        rows = list(ledger(self.f))
        rows[0]["paired"] = False
        with self.assertRaisesRegex(ValueError, "pair availability"):
            summarize(rows,self.f.day)
        rows[0]["clean_reasons"] = ["invalid"]
        with self.assertRaisesRegex(ValueError, "remain unknown"):
            summarize(rows,self.f.day)

    def test_bad_evidence(self):
        for kwargs in ({"off_phase":((2,2),)},{"phase_known":1},
                       {"orders":(State(self.t,bids=((100,-1),)),)},
                       {"bounds":(self.t,self.t-1)},{"orders":(State(1),),"bounds":None}):
            with self.assertRaises(ValueError):
                self.first(**kwargs)

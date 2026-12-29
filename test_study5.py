"""Regression tests for the synthetic transfer coverage gate."""

import contextlib
import io
import unittest

import study5 as study


class ReplayTests(unittest.TestCase):
    def test_only_report_changes(self):
        control = list(study.tape("Ash", 4, 70, control=True))
        conflict = list(study.tape("Ash", 4, 70))
        self.assertEqual(control[0], conflict[0])
        self.assertEqual(control[1][0][:5], conflict[1][0][:5])
        self.assertEqual(control[2:], conflict[2:])
        self.assertEqual(study.coverage(control) - study.coverage(conflict),
                         {(step, side) for step in range(1, 71) for side in study.SIDES})

    def test_persistent_until_matching_message(self):
        book = study.Ledger()
        tape = study.tape("Elm", 3, 2)
        self.assertTrue(book.finish_step(next(tape)))
        self.assertFalse(book.finish_step(next(tape)))
        self.assertEqual(set(book.live), {"a", "b", "c"})
        self.assertFalse(book.finish_step(next(tape)))
        self.assertTrue(book.finish_step(next(tape)))
        self.assertEqual(set(book.live), {"a", "c"})

    def test_final_report_at_tied_time(self):
        book = study.Ledger()
        self.assertTrue(book.finish_step([
            study.Event("add", "u", "ask", 41, 5, 7, 2),
            study.Event("add", "v", "ask", 41, 2, 7, 2)]))

    def test_duplicate_and_unknown(self):
        book = study.Ledger()
        order = study.Event("add", "u", "bid", 99, 1, 1, 1)
        book.finish_step([order])
        for event in (order, order._replace(order="z", action="delete"),
                      order._replace(action="delete", price=98)):
            with self.assertRaises(ValueError):
                book.finish_step([event])


class SupportTests(unittest.TestCase):
    def test_inclusive_floor(self):
        self.assertEqual(len(study.coverage(study.tape("Ash", 1, 60))), 1080)
        self.assertEqual(len(study.coverage(study.tape("Ash", 1, 61))), 1078)

    def test_intersection_and_missing(self):
        failures = {("Elm", i): None for i in range(1, 5)}
        result = study.investigate(failures)
        self.assertTrue(result.eligible)
        self.assertEqual(result.common, tuple(range(5, 49)))
        self.assertEqual(result.excluded[1], {"Elm": "missing"})
        failures["Birch", 5] = 61
        result = study.investigate(failures)
        self.assertGreaterEqual(min(result.per_source.values()), 44)
        self.assertFalse(result.eligible)

    def test_out_of_scope(self):
        for key in [("Ash", 49), ("unknown", 1)]:
            with self.assertRaises(ValueError):
                study.investigate({key: 1})

    def test_demo(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            study.main()
        self.assertIn("Common dates: 48  PASS", buffer.getvalue())
        self.assertIn("Common dates: 43  FAIL", buffer.getvalue())

"""Generated plan mutations and hand-calculated checks only."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/13D"))
import check_protocol as protocol
sys.path.pop(0)


class DraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol.read(protocol.PLAN)

    def reject(self, path, value):
        candidate = deepcopy(self.plan)
        item = candidate
        for component in path[:-1]:
            item = item[component]
        item[path[-1]] = value
        with self.subTest(path=path, value=value), self.assertRaises(ValueError):
            protocol.validate(candidate)

    def test_offline_draft_and_parent_pins(self):
        self.assertEqual(len(protocol.validate(self.plan)), 64)
        for key in ("production_access", "holdout_open", "publish"):
            self.reject([key], True)
        self.reject(["production_access"], 0)
        self.reject(["parents", "research/12D/gate.py"], "0" * 64)
        self.reject(["release", "authority"], "operator")

    def test_contradictory_claims_and_confidence_levels(self):
        self.reject(["inference", "primary"], [1, 5])
        self.reject(["inference", "secondary_divisor"], 3)
        self.reject(["inference", "pool_instruments"], True)
        for i in range(5):
            self.reject(["studies", i, "confidence"], 0.95 if i else 0.9875)
            self.reject(["studies", i, "left_loss"], self.plan["studies"][i]["right_loss"])
            self.reject(["studies", i, "positive_means"], "gain" if i == 2 else "harm")
        self.reject(["studies", 4, "quantiles"], [0.025, 0.975])

    def test_calendar_and_endpoint(self):
        self.reject(["calendar", "primary_blocks", 1, "role"], "train")
        self.reject(["calendar", "minimum_dates", "holdout"], 53)
        self.reject(["calendar", "development_excluded"], [])
        self.reject(["calendar", "size_and_uncertainty", "practical_brier_margin"], 0.001)
        self.reject(["outcome", "minimum"], 3)
        self.reject(["outcome", "prefix"], "inclusive")
        self.reject(["outcome", "anchor"], "new_best")

    def test_calibration_and_fit_cannot_expand(self):
        for key, value in (("maximum_offsets", 4), ("prevalence", 0), ("transfer", 2),
                           ("degraded", 1), ("neural", 18), ("role", "tune")):
            self.reject(["calibration", key], value)
        self.reject(["fit", "study3_fits"], 1)
        self.reject(["fit", "primary_logistic_fits"], 9)
        self.reject(["fit", "primary_tune"], "individual")

    def test_delay_label_and_mask_controls(self):
        self.reject(["feed", "formal_delay_ms"], 500)
        self.reject(["feed", "label_shift_ms"], 100)
        self.reject(["feed", "clean_fallback"], True)
        self.reject(["feed", "phase_fraction"], [0])

    def test_seed_pairing_and_budget(self):
        self.reject(["masked", "seeds"], [17, 41, 41])
        self.reject(["masked", "aggregation"], "score_mean_probability")
        self.reject(["masked", "formal_percent"], 25)
        self.reject(["masked", "masked_updates"], 256)
        self.reject(["masked", "tcn"], "primary")
        self.reject(["masked", "training_only_pretraining"], False)
        paired = {s: ({"x": value, "y": value}, {"y": 0.1, "x": 0.1})
                  for s, value in zip(protocol.SEEDS, [0.1, 0.2, 0.6])}
        self.assertAlmostEqual(protocol.paired_seed_delta(paired), 0.2)
        with self.assertRaises(ValueError):
            protocol.paired_seed_delta({17: paired[17]})
        paired[41][1].pop("y")
        with self.assertRaises(ValueError):
            protocol.paired_seed_delta(paired)

    def test_equal_source_mass_uneven_coverage(self):
        counts = {s: {"a": 2 + i, "b": 10 + i} for i, s in enumerate(protocol.STOCKS)}
        weights = protocol.transfer_weights(counts, 12)
        for (s, d), weight in weights.items():
            self.assertAlmostEqual(weight * counts[s][d], 1.5)
        self.assertAlmostEqual(sum(weights[k] * counts[k[0]][k[1]] for k in weights), 12)
        counts["PZU"].pop("a")
        with self.assertRaises(ValueError):
            protocol.transfer_weights(counts, 12)
        with self.assertRaises(ValueError):
            protocol.transfer_weights({"PKOBP": {"a": 1}}, 1)

    def test_transfer_scope_and_scaling(self):
        for key, value in (("target_stages", ["calibrate"]), ("sources", ["PEKAO", "PKOBP"]),
                           ("scaler_scope", "all"), ("weights", "equal_row"),
                           ("total_fit_weight", "per_model_n"), ("matched_formal", True),
                           ("legacy_replication", "enabled")):
            self.reject(["transfer", key], value)

    def test_grouped_label_joins_and_complete_seed_roster(self):
        self.reject(["release", "label_joins_per_instrument"], 5)
        self.reject(["release", "grouped_reads", "PEKAO"], [1, 2, 3])
        self.reject(["release", "crash_after_claim"], "retry")
        groups = {
            "PEKAO": [(m, None) for m in ["count", "order_aware", "train_prevalence", "count_delay_100ms"]]
                     + [(m, s) for m in ["scratch_5pct", "masked_5pct"] for s in (17, 41, 83)],
            "PKOBP": [("transfer_pekao", None), ("transfer_four", None)],
        }
        protocol.check_groups(groups)
        for change in ("drop", "duplicate", "leak"):
            bad = deepcopy(groups)
            if change == "drop":
                bad["PEKAO"].pop()
            elif change == "duplicate":
                bad["PEKAO"].append(("count", None))
            else:
                bad["PKOBP"].append(bad["PEKAO"].pop())
            with self.assertRaises(ValueError):
                protocol.check_groups(bad)

    def test_invalid_json_and_unknown_override(self):
        with self.assertRaises(ValueError):
            protocol.json.loads('{"study":1,"study":2}', object_pairs_hook=protocol.unique)
        with self.assertRaises(ValueError):
            protocol.validate({**self.plan, "grant": True})


if __name__ == "__main__":
    unittest.main()

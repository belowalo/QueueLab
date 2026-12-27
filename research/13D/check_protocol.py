"""Offline draft conformance only. No market-data adapter or live authorization."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLAN = Path(__file__).with_name("protocol-v0.2.json")
PARENTS = (
    "coordination/decisions/five.md", "research/09C/preregistration-draft.md",
    "research/09C/split_plan.json", "research/10D/protocol-supplement-v0.1.md",
    "research/10D/transfer_split.py", "research/10A/API.md", "research/10B/full-grid.md", "research/10C/config.json",
    "research/12A/ladder.py", "research/12A/scoring.py", "research/12C/design.json",
    "research/12D/gate.py", "research/12D/isolation-review-v0.1.md",
    "coordination/handoffs/12A.md", "coordination/handoffs/12B.md",
    "coordination/handoffs/12C.md", "coordination/handoffs/12D.md",
)
STOCKS = ["PEKAO", "KGHM", "PKNORLEN", "PZU"]
SEEDS = [17, 41, 83]
CONTRASTS = [
    ("count", "order_aware", "calibrated", "gain"),
    ("train_prevalence", "count", "calibrated", "gain"),
    ("count_delay_100ms", "count", "calibrated", "harm"),
    ("scratch_5pct", "masked_5pct", "raw", "gain"),
    ("transfer_pekao", "transfer_four", "calibrated", "gain"),
]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def unique(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, f"duplicate JSON property {name}")
        result[name] = value
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_constant=lambda value: require(False, f"invalid value {value}"))


def reference():
    split = read(ROOT / "research/09C/split_plan.json")
    require(split["production_access"] is False and split["status"] == "DRAFT", "Unsafe historical split")
    studies = []
    for number, (left, right, kind, sign) in enumerate(CONTRASTS, 1):
        studies.append({
            "study": number, "instrument": "PKOBP" if number == 5 else "PEKAO",
            "left_loss": left, "right_loss": right, "positive_means": sign,
            "probabilities": kind, "family": "primary" if number == 1 else "secondary",
            "confidence": 0.95 if number == 1 else 0.9875,
            "quantiles": [0.025, 0.975] if number == 1 else [0.00625, 0.99375],
        })
    return {
        "version": "0.2-draft", "production_access": False, "holdout_open": False, "publish": False,
        "parents": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in PARENTS},
        "calendar": {k: deepcopy(split[k]) for k in (
            "venue_timezone", "development_excluded", "ordinal_anchor", "schedule",
            "primary_blocks", "minimum_dates", "size_and_uncertainty",
        )},
        "outcome": {"key": ["instrument", "session", "t_ns", "side"], "prefix": "strict_lt",
                    "anchor": "original_same_side_best", "loss": "2*end_depth<=start_depth",
                    "unknown": "exclude_with_reason_on_common_keys", "scheduled": 1200, "minimum": 1080,
                    "phase": "provisional_scheduled_hours", "backfill": False},
        "studies": studies,
        "inference": {"primary": [1], "secondary": [2, 3, 4, 5], "secondary_divisor": 4,
                      "other_contrasts": "descriptive", "unit": "equal_date_paired_side_time_mean",
                      "bootstrap": "circular_60_slots_keep_missing_redraw_empty_linear",
                      "sensitivity": ["ten_slots", "leave_one_usable_date_out"], "pool_instruments": False},
        "fit": {"shared_C": [0.01, 0.1, 1.0], "tie": 1e-8, "primary_tune": "joint_equal_date_raw_brier",
                "primary_logistic_fits": 6, "forest_fits": 2, "imbalance_raw_fits": 1,
                "aggregate_detail_fits": 1, "count_only_and_ablation_fits": 4,
                "forest": {"trees": 128, "max_depth": 3, "seed": 1702},
                "study2_prevalence": "train_equal_date", "study3_model": "reuse_clean_count",
                "study3_fits": 0, "neural_runs": 18, "transfer_logistic_fits": 7},
        "calibration": {"role": "calibrate", "slope": 1, "clip": [1e-6, 0.999999],
                        "objective": "weighted_log_loss", "primary_pair": 2, "forests": 2,
                        "prevalence": 1, "aggregate_detail": 1, "count_reuse": 0, "degraded": 0, "neural": 0,
                        "transfer": 3, "maximum_offsets": 9},
        "feed": {"delay_ms": [0, 10, 100, 500, 1000], "formal_delay_ms": 100,
                 "batch_ms": [10, 100, 500, 1000], "phase_fraction": [0, 0.5],
                 "detail": ["aggregate", "count", "order_aware"], "label_shift_ms": 0,
                 "unavailable": "reason_and_pairwise_intersection", "clean_fallback": False},
        "masked": {"seeds": SEEDS[:], "label_percent": [5, 25, 100], "formal_percent": 5,
                   "aggregation": "paired_losses_then_seeds_within_date_then_dates",
                   "support": "common_keys_all_six_forecasts", "prefix_only": True,
                   "training_only_pretraining": True, "tuning": False, "calibration": False,
                   "architecture": "10C_width20_tanh", "tokens": 12, "mask_tokens": 3,
                   "scratch_updates": 256, "masked_updates": 128, "supervised_updates": 128,
                   "batch": 32, "learning_rate": 0.001, "diagnostic_checkpoint": 128,
                   "tcn": "descriptive_only"},
        "transfer": {"sources": STOCKS[:], "target": "PKOBP", "target_stages": ["score_prefix", "paired_join"],
                     "source_intersection": ["train", "tune", "calibrate"],
                     "transform": "own_best_bps_log1p_size_count_signed_log1p_flow",
                     "scaler_scope": "arm_source_train_only", "weights": "equal_stock_date_key",
                     "total_fit_weight": "pekao_train_rows_on_common_dates", "C_choice": "own_source_same_rule",
                     "calibrator": "own_source_only", "matched": "10D_date_side_rotating_sha256_17",
                     "matched_C": "reuse_four", "matched_formal": False, "legacy_replication": "disabled"},
        "release": {"grouped_reads": {"PEKAO": [1, 2, 3, 4], "PKOBP": [5]},
                    "label_joins_per_instrument": 1, "preclaim_prediction_pins": True,
                    "claim_unit": "campaign_instrument", "crash_after_claim": "consume",
                    "authority": "none", "permission_change": False},
    }


def compare_schema(actual, expected, field="plan"):
    require(type(actual) is type(expected), f"{field}: wrong type")
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{field}: missing or extra fields")
        for name in expected:
            compare_schema(actual[name], expected[name], f"{field}.{name}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{field}: inconsistent length")
        for index, child in enumerate(expected):
            compare_schema(actual[index], child, f"{field}[{index}]")
    else:
        require(actual == expected, f"{field}: unapproved change")


def validate(plan):
    """Closed draft allowlist with independent cross-field consistency checks."""
    compare_schema(plan, reference())
    cal = plan["calendar"]
    require([(b["role"], b["first"], b["last"]) for b in cal["primary_blocks"]] == [
        ("train", 1, 48), ("purge", 49, 49), ("tune", 50, 69), ("purge", 70, 70),
        ("calibrate", 71, 90), ("purge", 91, 91), ("holdout", 92, 151),
    ], "Split boundaries changed")
    require(cal["minimum_dates"] == {"train": 44, "tune": 18, "calibrate": 18,
                                     "holdout": 54, "transfer_holdout": 54}, "Coverage minima changed")
    require(cal["development_excluded"] == [f"2017-01-{i:02}" for i in (2, 3, 4, 5, 9, 10)],
            "Historic development cohort changed")
    require(cal["schedule"]["minimum_known_fraction_per_date"] * plan["outcome"]["scheduled"]
            == plan["outcome"]["minimum"], "Inconsistent eligibility floor")
    calibration = plan["calibration"]
    require(sum(calibration[k] for k in ("primary_pair", "forests", "prevalence", "aggregate_detail", "count_reuse",
                                         "degraded", "neural", "transfer")) == calibration["maximum_offsets"],
            "Calibration budget exceeded")
    mask = plan["masked"]
    require(len(mask["seeds"]) * len(mask["label_percent"]) * 2 == plan["fit"]["neural_runs"],
            "Unpaired masked budget")
    require(mask["scratch_updates"] == mask["masked_updates"] + mask["supervised_updates"], "Compute mismatch")
    family = plan["inference"]
    require(len(family["secondary"]) == family["secondary_divisor"], "Family size mismatch")
    for row in plan["studies"]:
        number = row["study"]
        require(number in family[row["family"]], "Contrast assigned to wrong family")
        tail = 0.025 / (1 if number == 1 else family["secondary_divisor"])
        require(row["confidence"] == 1 - 2 * tail and row["quantiles"] == [tail, 1 - tail], "Wrong tails")
        require(number in plan["release"]["grouped_reads"][row["instrument"]], "Incorrect label-read group")
    return sha256(canonical(plan).encode()).hexdigest()


def paired_seed_delta(pairs):
    """One date's 5% scratch-minus-masked difference on generated keyed losses."""
    require(set(pairs) == set(SEEDS), "Missing or extra seed")
    keys = set(pairs[SEEDS[0]][0])
    require(keys, "Empty comparison")
    gains = []
    for seed in SEEDS:
        scratch, masked = pairs[seed]
        require(scratch.keys() == masked.keys() == keys, "Different paired masks")
        require(all(type(v) in (int, float) and 0 <= v <= 1 for arm in (scratch, masked) for v in arm.values()),
                "Invalid squared loss")
        gains.append(math.fsum(scratch[k] - masked[k] for k in keys) / len(keys))
    return math.fsum(gains) / len(gains)


def transfer_weights(counts, reference_mass):
    """Training counts by source then usable date, excluding eligibility metadata."""
    require(set(counts) in ({"PEKAO"}, set(STOCKS)), "Invalid source pool")
    require(type(reference_mass) is int and reference_mass > 0, "Invalid PEKAO reference mass")
    dates = set(counts["PEKAO"])
    require(dates and all(set(days) == dates for days in counts.values()), "Unsynchronized source dates")
    require(all(type(n) is int and n > 0 for days in counts.values() for n in days.values()), "Bad row count")
    return {(stock, day): reference_mass / (len(counts) * len(dates) * n)
            for stock, dates_and_counts in counts.items() for day, n in dates_and_counts.items()}


def check_groups(groups):
    """Check proposed formal-arm rosters only. Never issue a token or join labels."""
    require(set(groups) == {"PEKAO", "PKOBP"}, "Exactly two instrument groups required")
    for instrument, studies in (("PEKAO", (1, 2, 3, 4)), ("PKOBP", (5,))):
        expected = set()
        for number in studies:
            for model in CONTRASTS[number - 1][:2]:
                for seed in SEEDS if number == 4 else [None]:
                    expected.add((model, seed))
        members = groups[instrument]
        require(len(members) == len(set(members)) and set(members) == expected,
                "Missing, duplicate, or cross-instrument arm")


if __name__ == "__main__":
    result = validate(read(PLAN))
    print("DRAFT ONLY · five-study checks passed · live access disabled")
    print("Canonical SHA-256:", result)

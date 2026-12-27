"""Audit the frozen exploratory Warsaw baseline against the 07C panel.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Transforms private panel rows into independently verified aggregate scores.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "private/runs/07C/panel"
BASELINE = ROOT / "private/runs/07-baseline"
SCRIPT = ROOT / "research/options/warsaw_baseline.py"
RUN = ROOT / "private/runs/08A"
DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
KEY = ("day", "t_ns", "side")
SIDES = ("ask", "bid")
STEP = 30_000_000_000
PROB_ATOL = 1e-7
SCORE_ATOL = 2e-14
SLOTS = tuple(f"{side}_{i}_" for side in ("bid", "ask") for i in range(1, 6))
SHAPE = ("concentration", "largest_share", "age_unknown_count",
         "age_min_s", "age_median_s", "age_max_s", "age_mean_s")
AGG = ("spread", "imbalance_l1", "imbalance_l5") + tuple(
    slot + field for slot in SLOTS for field in ("price", "size", "net_flow")
)
COUNTS = AGG + tuple(slot + "count" for slot in SLOTS)
FULL = COUNTS + tuple(slot + field for slot in SLOTS for field in SHAPE)
VIEWS = {"constant": (), "aggregate": AGG, "aggregate_with_count": COUNTS, "order_aware": FULL}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"{path.name} has a malformed header")
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows),
            f"{path.name} has a malformed row")
    return tuple(reader.fieldnames), rows


def row_key(row):
    side = row["side"]
    require(side in SIDES, f"unexpected side {side}")
    return row["day"], int(row["t_ns"]), side


def unique(rows, table):
    result = {}
    for row in rows:
        key = row_key(row)
        require(key not in result, f"{table}: duplicate key {key}")
        result[key] = row
    return result


def keyed_labels(features, labels):
    feature_map = unique(features, "features")
    label_map = unique(labels, "labels")
    require(feature_map.keys() == label_map.keys(), "features and labels have unpaired keys")
    return feature_map, label_map


def frozen_keys(days=DAYS):
    for day in days:
        # January Warsaw is UTC+1. Valid prediction starts are 09:00–13:59:30 UTC.
        opening = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc, hour=9)
        start = int(opening.timestamp()) * 10**9
        for i in range(600):
            for side in SIDES:
                yield day, start + i * STEP, side


def numeric(value):
    if value == "":
        return np.nan
    result = float(value)
    require(isfinite(result), "nonfinite CSV input")
    return result


def reflected(row, side, columns=FULL):
    """Use target-side origin and direction; slot names remain model column keys."""
    other = "bid" if side == "ask" else "ask"
    direction = -1 if side == "ask" else 1
    anchor = numeric(row[f"{side}_1_price"])
    values = [int(side == "ask")]
    for column in columns:
        if column.startswith(("bid_", "ask_")):
            slot, name = column.split("_", 1)
            source = side if slot == "bid" else other
            value = numeric(row[f"{source}_{name}"])
            if name.endswith("_price"):
                value = direction * (value - anchor)
        else:
            value = numeric(row[column])
            if column in ("imbalance_l1", "imbalance_l5"):
                value *= direction
        values.append(value)
    return values


def validate_features(features):
    missing = Counter()
    for (day, time, side), row in features.items():
        twin = features[(day, time, "bid" if side == "ask" else "ask")]
        require(all(row[column] == twin[column] for column in FULL), "pre-reflection side rows differ")
        bid = int(row["bid_1_price"])
        ask = int(row["ask_1_price"])
        require(bid > 0 and int(row["spread"]) == ask - bid > 0, "incorrect spread")
        sizes = {}
        for quote in ("bid", "ask"):
            previous = None
            sizes[quote] = []
            empty_seen = False
            for i in range(1, 6):
                slot = f"{quote}_{i}_"
                price = row[slot + "price"]
                size = int(row[slot + "size"])
                count = int(row[slot + "count"])
                unknown = int(row[slot + "age_unknown_count"])
                age_fields = [row[slot + name] for name in SHAPE[3:]]
                if price == "":
                    require(size == count == unknown == 0 and all(
                        row[slot + field] == "" for field in ("net_flow", *SHAPE[:2])
                    ), "invalid empty slot")
                    empty_seen = True
                else:
                    price = int(price)
                    require(not empty_seen and price > 0 and 0 < count <= size and 0 <= unknown <= count,
                            "invalid populated slot")
                    require(previous is None or (price < previous if quote == "bid" else price > previous),
                            "misordered price levels")
                    previous = price
                    require(isfinite(numeric(row[slot + "net_flow"])), "missing populated-slot flow")
                    concentration = numeric(row[slot + "concentration"])
                    largest = numeric(row[slot + "largest_share"])
                    require(0 < concentration <= largest + SCORE_ATOL and 0 < largest <= 1,
                            "invalid composition")
                if count == unknown:
                    require(all(value == "" for value in age_fields), "age value without observed age")
                else:
                    amin, median, amax, mean = map(numeric, age_fields)
                    require(0 < amin <= median <= amax and amin - SCORE_ATOL <= mean <= amax + SCORE_ATOL,
                            "invalid observed age range")
                sizes[quote].append(size)
        for n in (1, 5):
            left, right = (sum(sizes[name][:n]) for name in ("bid", "ask"))
            require(isclose(numeric(row[f"imbalance_l{n}"]), (left - right) / (left + right),
                            abs_tol=SCORE_ATOL), "invalid imbalance")
        missing.update(column for column in FULL if row[column] == "")
    return missing


def validate_labels(features, labels):
    exclusions = Counter()
    positives = Counter()
    verified_endpoint = Counter()
    maximum_start = {day: max(key[1] for key in features if key[0] == day) for day in DAYS}
    for key, row in labels.items():
        day, t_ns, side = key
        outcome = row["depth_loss"]
        if outcome == "":
            require(row["unknown_reason"] != "", "unknown outcome has no exclusion reason")
            exclusions[day, row["unknown_reason"]] += 1
            continue
        require(outcome in ("0", "1") and row["unknown_reason"] == "", "invalid outcome/exclusion")
        price, start, end = (int(row[name]) for name in (
            "start_price", "start_size", "end_size_at_start_price"
        ))
        require(start > 0 and end >= 0, "invalid known endpoint depth")
        before = features[key]
        require((price, start) == (int(before[f"{side}_1_price"]), int(before[f"{side}_1_size"])),
                "outcome start price/size differs from same-side predictors")
        require(int(outcome) == (2 * end <= start), "wrong half-depth endpoint")
        require(row["better_quote_at_end"] in ("0", "1"), "invalid better-quote label")
        after = features.get((day, t_ns + STEP, side))
        if after is None:
            require(t_ns == maximum_start[day], "missing within-day endpoint")
            verified_endpoint["final_endpoint_only_in_labels"] += 1
        else:
            offers = {int(after[f"{side}_{i}_price"]): int(after[f"{side}_{i}_size"])
                      for i in range(1, 6) if after[f"{side}_{i}_price"]}
            better = (lambda new, old: new > old) if side == "bid" else (lambda new, old: new < old)
            price_order = max if side == "bid" else min
            require(int(row["better_quote_at_end"]) == better(price_order(offers), price),
                    "endpoint better quote differs from next prefix")
            if price in offers:
                require(end == offers[price], "endpoint depth differs from next prefix")
                verified_endpoint["price_present_in_next_top_five"] += 1
            elif len(offers) < 5 or better(price, (min if side == "bid" else max)(offers)):
                require(end == 0, "endpoint depth must be zero in next prefix")
                verified_endpoint["price_absent_inside_next_top_five"] += 1
            else:
                verified_endpoint["price_beyond_next_top_five"] += 1
        positives[day, side] += int(outcome)
    return exclusions, positives, verified_endpoint

def prefix_masks(dates, day):
    train, test = dates < day, dates == day
    require(train.any() and test.any(), "empty training or test fold")
    return train, test


def fit_prefix(values, labels, dates, day):
    train, test = prefix_masks(dates, day)
    train_values = values[train]
    require(np.isfinite(labels[train]).all(), "training fold received unknown targets")
    if values.shape[1] == 0:
        return np.full(int(test.sum()), labels[train].mean()), {}
    medians = np.array([
        np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
        for column in train_values.T
    ])
    x_train = np.where(np.isnan(train_values), medians, train_values)
    x_test = np.where(np.isnan(values[test]), medians, values[test])
    centers = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    scales[scales == 0] = 1.0
    fit = LogisticRegression(
        penalty="l2", solver="lbfgs", C=1, max_iter=2000, fit_intercept=True,
        class_weight=None,
    )
    fit.fit((x_train - centers) / scales, labels[train])
    require(list(fit.classes_) == [0, 1], "training fold lacks both classes")
    probabilities = fit.predict_proba((x_test - centers) / scales)[:, 1]
    return probabilities, {
        "train_missing_cells": int(np.isnan(train_values).sum()),
        "test_missing_cells": int(np.isnan(values[test]).sum()),
        "all_missing_train_columns": int(np.isnan(train_values).all(axis=0).sum()),
        "max_solver_iterations": int(fit.n_iter_.max()),
    }


def probability_scores(labels, probabilities):
    require(len(labels) == len(probabilities) > 0, "unequal score inputs")
    require(all(outcome in (0, 1) for outcome in labels), "nonbinary score input")
    require(all(isfinite(p) and 0 <= p <= 1 for p in probabilities), "invalid probability")
    positive = sum(labels)
    require(0 < positive < len(labels), "need both classes for this audit")
    groups = defaultdict(list)
    bins = defaultdict(list)
    for outcome, probability in zip(labels, probabilities, strict=True):
        groups[probability].append(outcome)
        bins[min(int(probability * 10), 9)].append((outcome, probability))
    seen = seen_positive = 0
    precision_contributions = []
    for probability in sorted(groups, reverse=True):
        outcomes = groups[probability]
        added = sum(outcomes)
        seen += len(outcomes)
        seen_positive += added
        precision_contributions.append(added / positive * seen_positive / seen)
    return {
        "brier": fsum((y - p) ** 2 for y, p in zip(labels, probabilities, strict=True)) / len(labels),
        "ap": fsum(precision_contributions),
        "bands": [
            {"lower": i / 10, "n": len(bins[i]),
             "predicted": fsum(p for _, p in bins[i]) / len(bins[i]),
             "observed": sum(y for y, _ in bins[i]) / len(bins[i])}
            for i in sorted(bins)
        ],
    }


def gains(day_scores):
    return {
        name: fsum(fold["metrics"][name]["brier"] - fold["metrics"]["order_aware"]["brier"]
                   for fold in day_scores.values()) / len(day_scores)
        for name in ("aggregate", "aggregate_with_count")
    }


def compare(expected, actual, context, atol=SCORE_ATOL):
    """Compare JSON structures with a tight floating point bound."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(expected) == set(actual), f"{context}: different fields")
        return max((compare(value, actual[key], f"{context}.{key}", atol)
                    for key, value in expected.items()), default=0.0)
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), f"{context}: different length")
        return max((compare(a, b, f"{context}[{i}]", atol)
                    for i, (a, b) in enumerate(zip(expected, actual, strict=True))), default=0.0)
    if isinstance(expected, float):
        require(isinstance(actual, (int, float)) and isfinite(actual) and abs(expected - actual) <= atol,
                f"{context}: {expected:.17g} differs from {actual!r}")
        return abs(expected - actual)
    require(expected == actual, f"{context}: {expected!r} differs from {actual!r}")
    return 0.0


def load_baseline():
    spec = spec_from_file_location("locked_warsaw_baseline", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_baseline_reflection(module, features, keys, values):
    frame = pd.DataFrame([{**features[k], **{name: numeric(features[k][name]) for name in FULL}}
                          for k in keys])
    production = module.orient(frame)
    require(tuple(production.columns) == ("is_ask", *FULL), "baseline's reflected columns differ")
    np.testing.assert_array_equal(production.to_numpy(dtype=float), values)


def audit(panel=PANEL, baseline=BASELINE):
    manifest_path = panel / "manifest.json"
    metrics_path = baseline / "metrics.json"
    features_path = panel / "features.csv"
    labels_path = panel / "labels.csv"
    pred_path = baseline / "predictions.csv"
    inputs = {"manifest.json": manifest_path, "features.csv": features_path, "labels.csv": labels_path,
              "metrics.json": metrics_path, "predictions.csv": pred_path, "warsaw_baseline.py": SCRIPT}
    hashes = {name: digest(path) for name, path in inputs.items()}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    require(manifest["primary_key"] == list(KEY), "changed panel key definition")
    require(manifest["feature_views"] == {name: list(columns) for name, columns in VIEWS.items()},
            "panel allowlists differ from independent allowlists")
    require(manifest["continuous_trading"] == "provisional", "changed phase claim")
    require(manifest["source"] == metrics["source"], "baseline attribution differs")
    require(manifest["file_sha256"] == metrics["inputs"] == {
        name: hashes[name] for name in ("features.csv", "labels.csv")
    }, "panel or baseline input hashes differ")
    require(metrics["views"] == {
        name: ["is_ask", *columns] if columns else [] for name, columns in VIEWS.items()
    }, "baseline allowlists differ from independent allowlists")
    feature_header, feature_rows = read_csv(features_path)
    label_header, label_rows = read_csv(labels_path)
    pred_header, pred_rows = read_csv(pred_path)
    require(feature_header == KEY + FULL, "unexpected predictor schema")
    require(label_header == KEY + (
        "depth_loss", "better_quote_at_end", "start_price", "start_size",
        "end_size_at_start_price", "unknown_reason",
    ), "unexpected label schema")
    require(pred_header == KEY + tuple(VIEWS), "unexpected prediction schema")
    features, labels = keyed_labels(feature_rows, label_rows)
    require(sorted(features) == list(frozen_keys()), "panel does not cover the exact schedule")
    missing = validate_features(features)
    exclusions, positives, endpoint_checks = validate_labels(features, labels)
    keys = [key for key in sorted(features) if labels[key]["depth_loss"] != ""]
    require(sum(exclusions.values()) == 7200 - len(keys) == metrics["excluded"],
            "exclusion counts differ")
    require(all(0 < sum(positives[day, side] for side in SIDES) < sum(key[0] == day for key in keys)
                for day in DAYS), "single-class day")
    predictions = unique(pred_rows, "predictions")
    require(set(predictions) == {key for key in keys if key[0] in DAYS[3:]}, "incorrect prediction coverage")
    dates = np.array([key[0] for key in keys])
    labels_original = np.array([int(labels[key]["depth_loss"]) for key in keys])
    random.Random(41).shuffle(label_rows)
    require([row_key(row) for row in label_rows] != list(labels), "permutation was the identity")
    _, permuted = keyed_labels(feature_rows, label_rows)
    labels_shuffled = np.array([int(permuted[key]["depth_loss"]) for key in keys])
    np.testing.assert_array_equal(labels_original, labels_shuffled)

    reflected_values = np.array([reflected(features[key], key[2]) for key in keys])
    verify_baseline_reflection(load_baseline(), features, keys, reflected_values)
    day_scores = {}
    day_proofs = {}
    max_difference = 0.0
    for day in DAYS[3:]:
        train, test = prefix_masks(dates, day)
        expected_train_dates = list(DAYS[:DAYS.index(day)])
        require(list(np.unique(dates[train])) == expected_train_dates, "wrong chronological training prefix")
        train_indices = np.flatnonzero(train)
        test_indices = np.flatnonzero(test)
        require(all(keys[i][1] + STEP < keys[test_indices[0]][1] for i in train_indices),
                "training endpoint reaches evaluation date")
        truth = labels_original[test].tolist()
        permuted_truth = labels_shuffled[test].tolist()
        fold_details = {}
        fold_scores = {}
        for name, columns in VIEWS.items():
            width = len(columns) + 1 if columns else 0
            expected, fit_info = fit_prefix(reflected_values[:, :width], labels_shuffled, dates, day)
            observed = np.array([numeric(predictions[keys[j]][name]) for j in test_indices])
            require(np.all(np.isfinite(observed) & (observed >= 0) & (observed <= 1)),
                    f"{day}/{name}: invalid stored probabilities")
            difference = float(np.max(np.abs(expected - observed)))
            require(difference <= PROB_ATOL, f"{day}/{name}: refit probability error {difference:.17g}")
            fold_scores[name] = probability_scores(truth, observed.tolist())
            compare(fold_scores[name], probability_scores(permuted_truth, observed.tolist()), "permuted scores")
            max_difference = max(max_difference, difference)
            fold_details[name] = {"max_refit_probability_error": difference, **fit_info}
        day_scores[day] = {
            "training": int(train.sum()), "n": int(test.sum()), "positives": sum(truth),
            "prevalence": sum(truth) / len(truth), "metrics": fold_scores,
        }
        day_proofs[day] = {"training_dates": expected_train_dates, "by_view": fold_details}
    date_gains = gains(day_scores)
    score_error = compare(day_scores, metrics["dates"], "metrics.dates")
    gain_error = compare(date_gains, metrics["mean_gain"], "metrics.mean_gain")
    require(hashes == {name: digest(path) for name, path in inputs.items()}, "audit inputs changed during the run")
    return {
        "source": manifest["source"],
        "audit_changes": "Independent key alignment, side reflection, chronological refit, score and calibration checks.",
        "input_sha256": hashes,
        "schedule_keys": len(features), "scored_keys": len(keys),
        "heldout_keys": len(predictions), "excluded_by_day": {
            day: sum(n for (date, _), n in exclusions.items() if date == day) for day in DAYS
        },
        "exclusion_reasons": [{"day": day, "reason": reason, "count": count}
                              for (day, reason), count in sorted(exclusions.items())],
        "positive_by_day_and_side": {day: {side: positives[day, side] for side in SIDES} for day in DAYS},
        "outcome_end_checks_against_next_prefix": endpoint_checks,
        "missing_feature_cells": dict(sorted(missing.items())),
        "permuted_labels_equal": True,
        "production_reflection_equal": True,
        "max_refit_probability_abs_error": max_difference,
        "max_saved_score_abs_error": max(score_error, gain_error),
        "folds": day_proofs,
        "scores": day_scores,
        "mean_gain": date_gains,
    }


def main():
    result = audit()
    (RUN / "audit.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Verified", result["schedule_keys"], "panel keys and", result["heldout_keys"], "held-out keys")
    print("Refit max probability difference", result["max_refit_probability_abs_error"])
    print("Saved-score max difference", result["max_saved_score_abs_error"])
    print("Equal-date Brier gains", result["mean_gain"])


if __name__ == "__main__":
    main()

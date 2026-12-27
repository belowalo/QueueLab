"""Keyed probability and score verification for the six-date Warsaw study.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Changes are keyed comparison and score recomputation.
"""
from collections import defaultdict
import csv
from hashlib import file_digest
from math import fsum, isfinite

PROBABILITY_ATOL = 1e-12
HISTORICAL_BRIER_ATOL = 1e-9
SCORE_RECOMPUTE_ATOL = 2e-14
KEY_FIELDS = ("day", "t_ns", "side")
VIEWS = ("constant", "aggregate", "aggregate_with_count", "order_aware")


def digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def indexed_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or set(KEY_FIELDS) - set(rows.fieldnames):
            raise ValueError(f"Missing key fields in {path.name}")
        if len(rows.fieldnames) != len(set(rows.fieldnames)):
            raise ValueError(f"Duplicate fields in {path.name}")
        result = {}
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Malformed record in {path.name}")
            key = row["day"], int(row["t_ns"]), row["side"]
            if key in result:
                raise ValueError(f"Duplicate key in {path.name}")
            result[key] = row
    return result


def probabilities(path, mapping=None):
    mapping = mapping or {view: view for view in VIEWS}
    result = {}
    for key, row in indexed_rows(path).items():
        values = {target: float(row[source]) for target, source in mapping.items()}
        if not all(isfinite(value) and 0 <= value <= 1 for value in values.values()):
            raise ValueError(f"Invalid probability in {path.name}")
        result[key] = values
    return result


def compare_probabilities(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Unpaired prediction keys")
    groups = defaultdict(lambda: {"max_abs": 0.0, "above_tolerance": 0, "unequal": 0})
    worst = None
    maximum = 0.0
    for key in sorted(left):
        if left[key].keys() != right[key].keys():
            raise ValueError("Unpaired view columns")
        for view, p in left[key].items():
            q = right[key][view]
            if not (isfinite(p) and isfinite(q) and 0 <= p <= 1 and 0 <= q <= 1):
                raise ValueError("Invalid probability")
            delta = abs(p - q)
            group = groups[key[0], view]
            group["max_abs"] = max(group["max_abs"], delta)
            group["above_tolerance"] += delta > PROBABILITY_ATOL
            group["unequal"] += delta > 0
            if delta > maximum:
                maximum = delta
                worst = {"key": key, "view": view, "left": p, "right": q}
    return {
        "keys": len(left), "max_abs": maximum, "threshold": PROBABILITY_ATOL,
        "passes": maximum <= PROBABILITY_ATOL, "worst": worst,
        "above_tolerance": sum(v["above_tolerance"] for v in groups.values()),
        "unequal": sum(v["unequal"] for v in groups.values()),
        "by_day_view": {f"{day}/{view}": stats for (day, view), stats in sorted(groups.items())},
    }


def scores(target, prediction):
    by_probability = defaultdict(list)
    by_band = defaultdict(list)
    for y, p in zip(target, prediction, strict=True):
        by_probability[p].append(y)
        by_band[min(int(p * 10), 9)].append((y, p))
    positives = sum(target)
    if not 0 < positives < len(target):
        raise ValueError("Expected both classes in each held fold")
    tp = n = 0
    precision_terms = []
    for p in sorted(by_probability, reverse=True):
        group = by_probability[p]
        tp += sum(group)
        n += len(group)
        precision_terms.append((sum(group) / positives) * (tp / n))
    return {
        "brier": fsum((y - p) ** 2 for y, p in zip(target, prediction, strict=True)) / len(target),
        "ap": fsum(precision_terms),
        "bands": {
            band / 10: {
                "n": len(rows),
                "predicted": fsum(p for _, p in rows) / len(rows),
                "observed": sum(y for y, _ in rows) / len(rows),
            } for band, rows in sorted(by_band.items())
        },
    }


def keyed_scores(prediction, labels):
    grouped = defaultdict(lambda: ([], []))
    for key in sorted(prediction):
        if key not in labels or labels[key] not in ("0", "1"):
            raise ValueError("Unpaired or nonbinary label")
        for view, p in prediction[key].items():
            target, probs = grouped[key[0], view]
            target.append(int(labels[key]))
            probs.append(p)
    return {pair: scores(y, p) for pair, (y, p) in grouped.items()}


def brier_gains(score):
    days = sorted({day for day, _ in score})
    refs = ("aggregate", "aggregate_with_count")
    return {
        ref: fsum(score[day, ref]["brier"] - score[day, "order_aware"]["brier"] for day in days) / len(days)
        for ref in refs if all((day, ref) in score and (day, "order_aware") in score for day in days)
    }


def compare_scores(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Unpaired day/view metrics")
    maximum = defaultdict(float)
    mismatched_bands = 0
    for pair, a in left.items():
        b = right[pair]
        for field in ("brier", "ap"):
            maximum[field] = max(maximum[field], abs(a[field] - b[field]))
        a_bands, b_bands = a["bands"], b["bands"]
        if a_bands.keys() != b_bands.keys():
            mismatched_bands += 1
        for band in a_bands.keys() & b_bands.keys():
            for field in ("n", "predicted", "observed"):
                number = abs(a_bands[band][field] - b_bands[band][field])
                maximum["band_" + field] = max(maximum["band_" + field], number)
    return {
        "max_abs": dict(maximum), "day_view_with_different_populated_bands": mismatched_bands,
        "passes_historical_brier_check": maximum["brier"] < HISTORICAL_BRIER_ATOL,
    }


def saved_scores(receipt, *, from_08c=False):
    if from_08c:
        names = {"count": "aggregate_with_count", "full": "order_aware"}
        days = receipt["folds"]
    else:
        names = {view: view for view in VIEWS}
        days = receipt["dates"]
    return {
        (day, name): {
            "brier": values["brier"], "ap": values["ap"],
            "bands": {band["lower"]: {k: band[k] for k in ("n", "predicted", "observed")}
                      for band in values["bands"]},
        }
        for day, value in days.items()
        for view, name in names.items()
        for values in [value["metrics"][view]]
    }


def verify_saved_scores(prediction, labels, receipt, *, from_08c=False):
    score = keyed_scores(prediction, labels)
    checked = compare_scores(score, saved_scores(receipt, from_08c=from_08c))
    if checked["day_view_with_different_populated_bands"] or max(checked["max_abs"].values()) > SCORE_RECOMPUTE_ATOL:
        raise ValueError("Saved scores disagree with keyed recomputation")
    for view, value in brier_gains(score).items():
        reported = receipt["mean_gain"]["full_C1" if from_08c else view]
        if abs(value - reported) > SCORE_RECOMPUTE_ATOL:
            raise ValueError("Saved equal-date contrast disagrees with keyed recomputation")
    return score, checked

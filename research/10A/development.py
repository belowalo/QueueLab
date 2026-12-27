"""Private six-date studies 1 and 2 using the archived Warsaw predictions.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Changes are keyed scoring, earlier-day imbalance fits and diagnostics.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from math import fsum
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_info

from draft_models import logistic, make_predictions
from paired_eval import (Key, Outcome, Prediction, index, matched_quote_errors, pair_predictions,
                         paired_report, risk_coverage)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "private/runs/10A"
DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
STEP = 30_000_000_000
PANEL = "private/runs/07C/panel"
BASELINE = "private/runs/07-baseline"
ABLATIONS = "private/runs/08C/results"
LOCKED = {
    f"{PANEL}/manifest.json": "b2453729cdc9217cbb0ce67f4de9a0541542fde60eb91a694f12ece097f0243e",
    f"{PANEL}/features.csv": "1d6f287e9e2749ed6b95bc8550d3e8e78edfcf2547c0cd97f096b23de45088d6",
    f"{PANEL}/labels.csv": "d05da70bc454546dcc34ce27ca1326a0d207f9c46eb2b62ddbe0de3c36f039de",
    f"{BASELINE}/predictions.csv": "97676c94c23908d905c79675a49cb0d88eebab9a3cf22427695910cd9198be84",
    f"{BASELINE}/metrics.json": "39658ebcc62e6db7d3ac1c25db51646ce135eecc77b0568d893b5cc0ab807f42",
    f"{ABLATIONS}/predictions.csv": "9c5c3f23033adeb70d38098a989354134c8356c39baa26051536331130cb8a08",
    f"{ABLATIONS}/metrics.json": "a93af5eb0174019bc590e9af80b5eaffc1b14de9fdd71504f37aee56aa9f9bda",
}
BASE_MODELS = ("constant", "aggregate", "aggregate_with_count", "order_aware")
ARCHIVED_CONTROLS = ("composition", "unknown_age", "age_values", "placebo_1702",
                     "placebo_1703", "placebo_1704")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_inputs():
    hashes = {path: digest(ROOT / path) for path in LOCKED}
    require(hashes == LOCKED, "Locked inputs changed")
    return hashes


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_rows(path):
    rows = {}
    with (ROOT / path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Invalid header {path}")
        for row in reader:
            key = Key("PEKAO", row["day"], int(row["t_ns"]), row["side"])
            require(key not in rows and None not in row and None not in row.values(), f"Invalid row {path}")
            rows[key] = row
    return rows


def frozen_keys():
    for day in DAYS:
        start = datetime.strptime(day, "%Y%m%d").replace(hour=9, tzinfo=timezone.utc)
        for i in range(600):
            for side in ("ask", "bid"):
                yield Key("PEKAO", day, int(start.timestamp()) * 10**9 + i * STEP, side)


def archived_predictions(rows, view):
    return tuple(Prediction(key, float(row[view])) for key, row in sorted(rows.items()))


def imbalance_predictions(rows, labels, held_keys):
    """Two fixed inputs: target-side-oriented L1 imbalance and original side."""
    def matrix(keys):
        return np.array([
            [float(rows[key]["imbalance_l1"] or "nan") * (-1 if key.side == "ask" else 1),
             int(key.side == "ask")] for key in keys
        ])

    forecast = []
    audit = {}
    for day in DAYS[3:]:
        train_keys = [key for key in sorted(rows) if key.session < day and labels[key].depth_loss is not None]
        test_keys = [key for key in held_keys if key.session == day]
        model = logistic().fit(matrix(train_keys), [labels[key].depth_loss for key in train_keys])
        model_probabilities = model.predict_proba(matrix(test_keys))[:, 1]
        forecast.extend(make_predictions(test_keys, model_probabilities))
        audit[day] = {
            "train_dates": sorted({key.session for key in train_keys}), "train_n": len(train_keys),
            "test_n": len(test_keys), "iterations": int(model.steps[-1][1].n_iter_[0]),
            "missing_train_imbalance": sum(rows[key]["imbalance_l1"] == "" for key in train_keys),
            "missing_test_imbalance": sum(rows[key]["imbalance_l1"] == "" for key in test_keys),
        }
    return tuple(forecast), audit


def summarize_bins(report, arm):
    days = report["daily"]
    output = []
    for day, stats in days.items():
        for band in stats[arm]["bands"]:
            output.append({"session": day, **band})
    for band in range(10):
        records = [(entry, day[arm]["n"]) for day in days.values() for entry in day[arm]["bands"]
                   if entry["band"] == band]
        if not records:
            continue
        weight = fsum(entry["n"] / n for entry, n in records)
        output.append({
            "session": "equal_date", "band": band, "lower": band / 10,
            "n": sum(entry["n"] for entry, _ in records),
            "mean_probability": fsum(entry["n"] * entry["mean_probability"] / n
                                     for entry, n in records) / weight,
            "frequency": fsum(entry["n"] * entry["frequency"] / n for entry, n in records) / weight,
        })
    return output


def risk_table(comparisons):
    daily = []
    for model, pairing in comparisons.items():
        for row in risk_coverage(pairing, anchor="reference"):
            daily.append({"model": model, **row})
    equal_date = []
    for model in comparisons:
        for requested in sorted({row["requested"] for row in daily}):
            rows = [row for row in daily if row["model"] == model and row["requested"] == requested]
            equal_date.append({
                "model": model, "session": "equal_date", "requested": requested, "anchor": "count",
                "n": sum(row["n"] for row in rows), "positive": sum(row["positive"] for row in rows),
                **{name: fsum(row[name] for row in rows) / len(rows) for name in
                   ("actual", "reference_brier", "candidate_brier", "reference_error_rate", "candidate_error_rate")},
            })
    return daily + equal_date


def examples(pairing, records):
    """Select by count forecast within each declared descriptive category."""
    groups = (
        ("improved_with_loss", lambda row: row.better_quote is True and row.y == 1),
        ("improved_without_loss", lambda row: row.better_quote is True and row.y == 0),
        ("count_false_alarm_improved", lambda row: row.better_quote is True and row.y == 0 and row.reference >= .5),
        ("count_false_alarm_not_improved", lambda row: row.better_quote is False and row.y == 0 and row.reference >= .5),
    )
    output = {}
    for name, mask in groups:
        candidates = [row for row in pairing.rows if mask(row)]
        chosen = min(candidates, key=lambda row: (-row.reference, row.key)) if candidates else None
        output[name] = ({
            "key": chosen.key, "loss": chosen.y, "better_quote": chosen.better_quote,
            "count_probability": chosen.reference, "full_probability": chosen.candidate,
            "start_depth": int(records[chosen.key]["start_size"]),
            "end_depth_at_start_price": int(records[chosen.key]["end_size_at_start_price"]),
        } if chosen else None)
    return output


def write_csv(path, rows):
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    inputs = verify_inputs()
    source = read_json(f"{PANEL}/manifest.json")["source"]
    features = read_rows(f"{PANEL}/features.csv")
    label_rows = read_rows(f"{PANEL}/labels.csv")
    base_rows = read_rows(f"{BASELINE}/predictions.csv")
    control_rows = read_rows(f"{ABLATIONS}/predictions.csv")
    schedule = list(frozen_keys())
    require(set(schedule) == features.keys() == label_rows.keys(), "Wrong development schedule")
    held = [key for key in schedule if key.session in DAYS[3:]]
    require(set(held) == base_rows.keys() == control_rows.keys(), "Wrong held key coverage")
    labels = index(
        (Outcome(key, int(row["depth_loss"]) if row["depth_loss"] else None,
                 bool(int(row["better_quote_at_end"])) if row["better_quote_at_end"] else None,
                 row["unknown_reason"] or None) for key, row in label_rows.items()), "labels"
    )
    evaluation = [labels[key] for key in held]
    predictions = {name: archived_predictions(base_rows, name) for name in BASE_MODELS}
    predictions["imbalance_l1"], imbalance_audit = imbalance_predictions(features, labels, held)
    matrices = {name: pair_predictions(evaluation, predictions["aggregate_with_count"], p)
                for name, p in predictions.items() if name != "aggregate_with_count"}
    study1 = paired_report(matrices["order_aware"])
    check_shuffled = list(evaluation)
    random.Random(41).shuffle(check_shuffled)
    require(paired_report(pair_predictions(check_shuffled, predictions["aggregate_with_count"],
                                          predictions["order_aware"])) == study1, "Key permutation changed score")
    study2 = paired_report(pair_predictions(evaluation, predictions["constant"], predictions["aggregate_with_count"]))
    study1_baseline = read_json(f"{BASELINE}/metrics.json")
    require(abs(study1["equal_date_brier_gain"] - study1_baseline["mean_gain"]["aggregate_with_count"]) < 1e-14,
            "Original primary result changed")
    controls = {}
    count_control = archived_predictions(control_rows, "count")
    require(count_control == predictions["aggregate_with_count"], "08C count comparator differs from archive")
    for name in ARCHIVED_CONTROLS:
        controls[name] = paired_report(pair_predictions(evaluation, count_control, archived_predictions(control_rows, name)))
    original_controls = read_json(f"{ABLATIONS}/metrics.json")
    require(all(abs(value["equal_date_brier_gain"] - original_controls["mean_gain"][name]) < 1e-14
                for name, value in controls.items()), "08C control scores changed")

    all_reports = {name: paired_report(pairing) for name, pairing in matrices.items()}
    reliability = [{"model": "aggregate_with_count", **row} for row in summarize_bins(study1, "reference")]
    for name, report in all_reports.items():
        reliability.extend({"model": name, **row} for row in summarize_bins(report, "candidate"))
    risk = risk_table({name: matrices[name] for name in ("constant", "imbalance_l1", "order_aware")})
    quote_errors = []
    for name, pairing in matrices.items():
        quote_errors.extend({"compared_with_count": name, **row} for row in matched_quote_errors(pairing))
    daily_support = {}
    names = tuple(next(iter(features.values())))
    columns = tuple(name for name in names if name not in ("day", "t_ns", "side"))
    for day in DAYS:
        keys = [key for key in schedule if key.session == day]
        support = Counter(labels[key].depth_loss for key in keys)
        daily_support[day] = {
            "scheduled": len(keys), "known": support[0] + support[1], "positive": support[1],
            "unknown": support[None], "better_quote": sum(labels[key].better_quote is True for key in keys),
            "missing_feature_cells": sum(features[key][name] == "" for key in keys for name in columns),
            "excluded_reasons": dict(Counter(labels[key].unknown_reason for key in keys if labels[key].depth_loss is None)),
        }
    require(verify_inputs() == inputs, "An input changed during scoring")
    pools = [{k: v for k, v in info.items() if k != "filepath"} for info in threadpool_info()]
    require(all(p["num_threads"] == 1 for p in pools), "Single-thread check failed")
    output.mkdir(exist_ok=False)
    data = {
        "source": source, "changes": "Keyed scores, expanding imbalance fits, quote subgroups and forecast diagnostics.",
        "status": "exploratory scheduled-hours cohort; exchange phase provisional",
        "primary_paired_count_minus_full": study1, "fragility_prevalence_minus_count": study2,
        "count_minus_other_models": all_reports, "count_minus_archived_controls": controls,
        "placebo_equal_date_seed_mean": fsum(controls[name]["equal_date_brier_gain"] for name in ARCHIVED_CONTROLS
                                           if name.startswith("placebo_")) / 3,
        "imbalance_diagnostic": imbalance_audit, "base_support": daily_support,
        "quote_examples_private": examples(matrices["order_aware"], label_rows),
        "label_permutation_exact": True, "thread_pools": pools,
        "inputs_sha256": inputs,
        "prior_archive_reproduction_gate": {"tolerance": 1e-12, "max_observed_difference": 5.905227418168124e-10,
                                          "status": "FAIL retained from 09A"},
        "intervals": {"status": "not estimated on three held dates", "descriptive": "leave-one-date-out included"},
    }
    (output / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output / "reliability.csv", reliability)
    write_csv(output / "risk_coverage.csv", risk)
    write_csv(output / "quote_errors.csv", quote_errors)
    write_csv(output / "imbalance_predictions.csv", [
        {"instrument": p.key.instrument, "session": p.key.session, "t_ns": p.key.t_ns, "side": p.key.side,
         "model": "imbalance_l1", "scenario": "development_clean", "probability": p.probability}
        for p in predictions["imbalance_l1"]
    ])
    with TemporaryDirectory(prefix="mpl-", dir=output) as name:
        os.environ["MPLCONFIGDIR"] = name
        from plots import make_figures
        make_figures(output, reliability, risk)
    artifacts = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    receipt = {"source": source, "changes": data["changes"], "input_sha256": inputs, "output_sha256": artifacts}
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Study 1 count-minus-full Brier", study1["equal_date_brier_gain"])
    print("Study 2 prevalence-minus-count Brier", study2["equal_date_brier_gain"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="development", help="Fresh directory under private/runs/10A")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Expected a simple directory name")
    run(RUN / args.name)


if __name__ == "__main__":
    main()

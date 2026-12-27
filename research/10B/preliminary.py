"""Private PEKAO Study 3 development run on six pinned sessions.

Adam Marszałek (2023), WSELOB-2017, Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Changes: reconstruct delayed and batched inputs, preserve locked labels and fit
one clean count model per fold for paired fixed-delay scoring.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from queuelab.warsaw_book import snapshots
from queuelab.warsaw_targets import DAYS, KEY, VIEWS, grid
from scenarios import Scenario, rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/options"))
import warsaw_baseline as locked

RUN_ROOT = ROOT / "private/runs/10B"
INPUTS = {
    "private/runs/07/PEKAO_lob_2017_zlib.h5": "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6",
    "src/queuelab/warsaw_book/__init__.py": "e67ce19bd7654d998df15f318ca42c8f202415b25b893dd6d2f7e8f1690c84d2",
    "research/options/warsaw_baseline.py": "cdfcf74d3dfed18ccae68eb6366ce6220be9ea79ad4ecabaf6029c10fd74a0e7",
    "private/runs/07C/panel/features.csv": "1d6f287e9e2749ed6b95bc8550d3e8e78edfcf2547c0cd97f096b23de45088d6",
    "private/runs/07C/panel/labels.csv": "d05da70bc454546dcc34ce27ca1326a0d207f9c46eb2b62ddbe0de3c36f039de",
    "private/runs/07-baseline/predictions.csv": "97676c94c23908d905c79675a49cb0d88eebab9a3cf22427695910cd9198be84",
}
SOURCE = {
    "author": "Adam Marszałek", "year": 2023, "dataset": "WSELOB-2017",
    "release": "Mendeley Data V1", "doi": "https://doi.org/10.17632/3g4mhdp899.1",
    "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Strict-prefix delayed and batched inputs, nested clean views and paired Brier scores.",
}
CLEAN = Scenario("fixed")
DELAYED = Scenario("fixed", 100)
ALIGNED = Scenario("batch", 100)
OFFSET = Scenario("batch", 100, 50)
KEYS = list(KEY)
DETAILS = list(VIEWS["order_aware"])
COUNT = list(VIEWS["aggregate_with_count"])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keyed(frame):
    return frame.set_index(KEYS, verify_integrity=True).sort_index()


def telemetry(audit):
    known = audit[audit.unavailable_reason.isna()]
    decisions = known.index.get_level_values("t_ns")
    lag = decisions - known.source_cutoff_ns
    staleness = decisions - known.last_event_ns
    return {
        "scheduled": len(audit), "available": len(known),
        "reasons": dict(Counter(audit.unavailable_reason.dropna())),
        "cutoff_lag_ns_min_max": [int(lag.min()), int(lag.max())] if len(known) else None,
        "input_event_age_ns_p50_max": [int(staleness.median()), int(staleness.max())]
        if len(known) else None,
    }


def build(day, scenario, view):
    started, cpu = perf_counter(), process_time()
    records = list(rows(day, grid(day)[:-1], scenario, snapshots, view))
    metadata = pd.DataFrame(meta for meta, _ in records)
    metadata["last_event_ns"] = pd.array(
        [meta["last_event_ns"] for meta, _ in records], dtype="Int64"
    )
    audit = keyed(metadata)
    features = keyed(pd.DataFrame(
        {**{key: meta[key] for key in KEYS}, **(values or dict.fromkeys(VIEWS[view]))}
        for meta, values in records
    ))
    return audit, features, {
        **telemetry(audit), "wall_s": perf_counter() - started, "cpu_s": process_time() - cpu,
    }


def clean_fold(data, delayed, audit, archived, day):
    train = data[data.day < day]
    held = data[data.day == day]
    if not len(train) or not len(held) or train.depth_loss.isna().any():
        raise ValueError("invalid clean expanding fold")
    cols = ["is_ask", *COUNT]
    model = locked.make_pipeline(
        locked.SimpleImputer(strategy="median", keep_empty_features=True),
        locked.StandardScaler(), locked.LogisticRegression(max_iter=2000, C=1),
    )
    fit_started = perf_counter()
    model.fit(locked.orient(train)[cols], train.depth_loss.to_numpy(dtype=int))
    fit_s = perf_counter() - fit_started
    score_started = perf_counter()
    clean_probability = model.predict_proba(locked.orient(held)[cols])[:, 1]
    clean = keyed(held)
    clean["p_clean"] = clean_probability
    # Align by immutable observation keys before pairing probabilities or labels.
    saved = archived.xs(day, level="day", drop_level=False)
    pd.testing.assert_index_equal(clean.index, saved.index)
    max_count_error = float(np.max(np.abs(clean.p_clean - saved.aggregate_with_count)))
    if max_count_error > 1e-12:
        raise ValueError(f"clean count predictions differ from locked baseline on {day}")
    held_audit = audit.loc[clean.index].copy()
    valid = held_audit.unavailable_reason.isna()
    if not valid.any():
        raise ValueError(f"no paired predictions on {day}")
    valid_keys = held_audit.index[valid]
    delayed_view = delayed.loc[valid_keys].reindex(columns=DETAILS).reset_index()
    delayed_probability = model.predict_proba(locked.orient(delayed_view)[cols])[:, 1]
    held_audit["p_clean"] = clean.p_clean
    held_audit["p_delayed"] = np.nan
    held_audit.loc[valid_keys, "p_delayed"] = delayed_probability
    pair = held_audit.loc[valid_keys]
    truth = clean.loc[valid_keys, "depth_loss"].to_numpy(dtype=int)
    clean_metrics = locked.report(truth, pair.p_clean.to_numpy())
    delayed_metrics = locked.report(truth, pair.p_delayed.to_numpy())

    # The detail ablation uses the untouched archived clean-only nested model arms.
    y = clean.depth_loss.to_numpy(dtype=int)
    nested = {view: locked.report(y, saved[view].to_numpy())["brier"]
              for view in ("aggregate", "aggregate_with_count", "order_aware")}
    return held_audit.reset_index(), {
        "training": len(train), "scheduled": 1200, "known_labels": len(clean),
        "paired": len(pair), "positives_paired": int(truth.sum()),
        "coverage": len(pair) / 1200, "clean_brier_all_known": locked.report(y, clean_probability)["brier"],
        "paired_clean": clean_metrics, "paired_delayed": delayed_metrics,
        "delay_harm": delayed_metrics["brier"] - clean_metrics["brier"],
        "clean_nested_brier": nested, "max_abs_clean_probability_error_vs_archive": max_count_error,
        "fit_wall_s": fit_s, "score_wall_s": perf_counter() - score_started,
    }


def run(destination):
    started, cpu = perf_counter(), process_time()
    if destination.resolve() != destination or destination.parent != RUN_ROOT:
        raise ValueError("destination must remain inside the private 10B output root")
    if destination.exists():
        raise FileExistsError(destination)
    for path, expected in INPUTS.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"locked input changed: {path}")

    panel = ROOT / "private/runs/07C/panel"
    features = pd.read_csv(panel / "features.csv", dtype={"day": str})
    labels = pd.read_csv(panel / "labels.csv", dtype={"day": str})
    archived = keyed(pd.read_csv(ROOT / "private/runs/07-baseline/predictions.csv",
                                 dtype={"day": str}))
    data = locked.aligned(features, labels)
    expected_keys = pd.MultiIndex.from_tuples(
        [(day, t, side) for day in DAYS for t in grid(day)[:-1] for side in ("ask", "bid")],
        names=KEYS,
    )
    pd.testing.assert_index_equal(keyed(features).index, expected_keys)
    pd.testing.assert_index_equal(keyed(labels).index, expected_keys)
    if len(data) != 7200:
        raise ValueError("locked development label coverage changed")

    results, predictions, day_inputs = {}, [], {}
    for day in DAYS:
        clean_meta, clean, clean_stats = build(day, CLEAN, "order_aware")
        original = keyed(features[features.day.eq(day)])
        pd.testing.assert_frame_equal(clean, original, check_dtype=False,
                                      check_exact=False, rtol=1e-14, atol=1e-14)
        delayed_meta, delayed, delayed_stats = build(day, DELAYED, "aggregate_with_count")
        aligned_meta, aligned, aligned_stats = build(day, ALIGNED, "aggregate_with_count")
        offset_meta, offset, offset_stats = build(day, OFFSET, "aggregate_with_count")
        for meta in (clean_meta, delayed_meta, aligned_meta, offset_meta):
            pd.testing.assert_index_equal(meta.index, original.index)
        pd.testing.assert_frame_equal(delayed, aligned, check_exact=True)
        timing_columns = ["source_cutoff_ns", "flow_cutoff_ns", "last_event_ns", "unavailable_reason"]
        pd.testing.assert_frame_equal(delayed_meta[timing_columns], aligned_meta[timing_columns])
        shared = offset_meta.unavailable_reason.isna() & aligned_meta.unavailable_reason.isna()
        offset_diff = offset.loc[shared].ne(aligned.loc[shared]).any(axis=1)
        day_inputs[day] = {
            CLEAN.name: clean_stats, DELAYED.name: delayed_stats,
            ALIGNED.name: aligned_stats, OFFSET.name: offset_stats,
            "batch_phase_common_keys": int(shared.sum()),
            "batch_phase_keys_with_different_count_inputs": int(offset_diff.sum()),
        }
        if day in DAYS[3:]:
            prediction, metrics = clean_fold(data, delayed, delayed_meta, archived, day)
            predictions.append(prediction)
            results[day] = metrics

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        probability_file = stage / "predictions.csv"
        pd.concat(predictions).to_csv(probability_file, index=False, lineterminator="\n")
        summary = {
            "source": SOURCE, "instrument": "PEKAO", "inputs": INPUTS,
            "phase": "scheduled_hours_provisional", "features": ["is_ask", *COUNT],
            "dates": results, "inputs_per_date": day_inputs,
            "equal_date_delay_harm": float(np.mean([r["delay_harm"] for r in results.values()])),
            "predictions_sha256": digest(probability_file),
            "wall_s": perf_counter() - started, "cpu_s": process_time() - cpu,
        }
        (stage / "metrics.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    arguments = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", arguments.run):
        parser.error("run must be a simple identifier")
    summary = run(RUN_ROOT / arguments.run)
    print(json.dumps({name: summary[name] for name in (
        "equal_date_delay_harm", "wall_s", "cpu_s", "predictions_sha256",
    )}))


if __name__ == "__main__":
    main()


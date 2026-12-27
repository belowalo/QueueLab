"""PEKAO development-only Study 3 delay and publication sweep.

Adam Marszałek (2023), WSELOB-2017, Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Changes: delayed and batched strict-prefix features and paired clean-model scoring.
"""
import argparse
from itertools import chain
import json
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter, process_time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/10B"))
from preliminary import COUNT, DETAILS, INPUTS, KEYS, SOURCE, build, digest, keyed, locked
from scenarios import DELAYS_MS, MS, Scenario
from queuelab.warsaw_targets import DAYS, STEP_NS, grid

RUNS = ROOT / "private/runs/11B"
TRAINING = "count_clean_expanding_C1"
CLEAN = Scenario("fixed")
CASES = tuple(chain(
    (Scenario("fixed", delay) for delay in DELAYS_MS),
    (Scenario("batch", width, phase)
     for width in DELAYS_MS[1:] for phase in (0, width // 2)),
))
ALIAS = {Scenario("batch", width).name: Scenario("fixed", width).name
         for width in DELAYS_MS[1:]}
ALIAS[Scenario("batch", 1000, 500).name] = Scenario("fixed", 500).name
TIMING_FIELDS = ["source_cutoff_ns", "flow_cutoff_ns", "last_event_ns", "unavailable_reason"]
FROZEN_10B = {
    "research/10B/scenarios.py": "9b63354612c5d9c78ac57dc992323fc6ba14cb8786d84a3b97329e365709b9ce",
    "research/10B/preliminary.py": "5205d9a26a02903e4eded211d540b98affa4fd257f69a34083e69a7f8787f2b6",
    "private/runs/10B/development/predictions.csv": "2164448e1cb45857bf6cf705306d63888e315122d5214f85b67998536bc6a300",
}


def ensure_index(frame, expected):
    if not frame.index.is_unique:
        raise ValueError("duplicate observation keys")
    pd.testing.assert_index_equal(frame.index, expected)


def select_count(inputs):
    # The frozen reflection loops over the full schema. Suppressed columns have
    # no values available and are excluded before the model receives its matrix.
    return locked.orient(inputs.reindex(columns=DETAILS).reset_index())[["is_ask", *COUNT]]


def predict(model, inputs, meta):
    ensure_index(inputs, meta.index)
    available = meta.unavailable_reason.isna()
    result = pd.Series(np.nan, index=meta.index, name="probability")
    design = select_count(inputs.loc[available])
    missing = {column: int(n) for column, n in design.isna().sum().items() if n}
    if available.any():
        probabilities = model.predict_proba(design)[:, 1]
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("invalid probability")
        result.loc[available] = probabilities
    return result, missing


def score_pair(truth, clean, candidate, shared=None):
    """Compute losses only on a unique, key-validated common cohort."""
    if not truth.index.is_unique:
        raise ValueError("duplicate observation keys")
    ensure_index(clean, truth.index)
    ensure_index(candidate, truth.index)
    eligible = truth.notna() & clean.notna() & candidate.notna()
    if shared is not None:
        ensure_index(shared, truth.index)
        eligible &= shared
    y = truth.loc[eligible].astype(int)
    clean_p, candidate_p = clean.loc[eligible], candidate.loc[eligible]
    p0_loss = (y - clean_p) ** 2
    p1_loss = (y - candidate_p) ** 2
    losses = pd.DataFrame({"clean_loss": p0_loss, "scenario_loss": p1_loss})
    if y.empty:
        summary = {"paired": 0, "positives": 0, "clean_brier": None, "brier": None,
                   "delay_harm": None, "changed_probabilities": 0}
    else:
        summary = {
            "paired": len(y), "positives": int(y.sum()), "clean_brier": float(p0_loss.mean()),
            "brier": float(p1_loss.mean()), "delay_harm": float((p1_loss - p0_loss).mean()),
            "changed_probabilities": int(clean_p.ne(candidate_p).sum()),
        }
    return summary, losses


def compare_features(left, right, left_meta, right_meta):
    ensure_index(left, right.index)
    common = left_meta.unavailable_reason.isna() & right_meta.unavailable_reason.isna()
    first, second = left.loc[common], right.loc[common]
    equal = first.eq(second) | (first.isna() & second.isna())
    return {"common_input_keys": int(common.sum()), "changed_input_keys": int((~equal.all(axis=1)).sum())}


def fit_clean(data, day):
    train = data[data.day < day]
    model = locked.make_pipeline(
        locked.SimpleImputer(strategy="median", keep_empty_features=True),
        locked.StandardScaler(), locked.LogisticRegression(max_iter=2000, C=1),
    )
    model.fit(locked.orient(train)[["is_ask", *COUNT]], train.depth_loss.to_numpy(dtype=int))
    return model, len(train)


def assert_alias(tables, estimate=None):
    for case, reference in ALIAS.items():
        meta, features = tables[case]
        other, baseline = tables[reference]
        pd.testing.assert_frame_equal(meta[TIMING_FIELDS], other[TIMING_FIELDS], check_exact=True)
        pd.testing.assert_frame_equal(features, baseline, check_exact=True)
        if estimate is not None:
            pd.testing.assert_series_equal(estimate[case], estimate[reference], check_exact=True)


def verify_lag(meta, case):
    expected = case.period_ms
    if case.kind == "batch" and case.phase_ms:
        expected //= 2
    decisions = meta.index.get_level_values("t_ns")
    if ((decisions - meta.source_cutoff_ns != expected * MS).any()
            or (meta.source_cutoff_ns - meta.flow_cutoff_ns != STEP_NS).any()):
        raise ValueError(f"unexpected source or flow cutoff in {case.name}")


def evaluate(day, data, tables, truth, archived, preliminary):
    started = perf_counter()
    model, n_train = fit_clean(data, day)
    estimates, missing = {}, {}
    for case in CASES:
        name = case.name
        meta, values = tables[name]
        estimates[name], missing[name] = predict(model, values, meta)
    clean = estimates[CLEAN.name]
    saved = archived.xs(day, level="day", drop_level=False)
    ensure_index(saved, truth.index)
    zero_error = float(np.max(np.abs(clean - saved.aggregate_with_count)))
    if not np.isfinite(zero_error) or zero_error > 1e-12:
        raise ValueError("zero-delay clean prediction parity failed")
    old = preliminary.xs(day, level="day", drop_level=False)
    ensure_index(old, truth.index)
    for current, former in ((clean, old.p_clean), (estimates["fixed_100ms"], old.p_delayed)):
        np.testing.assert_allclose(current, former, rtol=0, atol=1e-12, equal_nan=True)
    assert_alias(tables, estimates)
    common = truth.notna()
    for probabilities in estimates.values():
        common &= probabilities.notna()

    outcomes, exports = {}, []
    for case in CASES:
        name = case.name
        probability = estimates[name]
        pair, losses = score_pair(truth, clean, probability)
        sensitivity, _ = score_pair(truth, clean, probability, common)
        outcomes[name] = {
            **pair, "common_grid": sensitivity, "available": int(probability.notna().sum()),
            "coverage": pair["paired"] / len(truth), "missing_numeric_inputs": missing[name],
        }
        meta = tables[name][0]
        export = meta.assign(
            instrument="PEKAO", model=TRAINING, p_clean=clean, probability=probability,
            clean_loss=losses.clean_loss, scenario_loss=losses.scenario_loss, common_grid=common,
        )
        exports.append(export.reset_index())
    return outcomes, exports, {"train_keys": n_train, "known_labels": int(truth.notna().sum()),
                               "max_zero_probability_error": zero_error, "wall_s": perf_counter() - started}


def run(output):
    started, cpu_started = perf_counter(), process_time()
    if output.resolve() != output or output.parent != RUNS:
        raise ValueError("keep output in the private 11B run directory")
    if output.exists():
        raise FileExistsError(output)
    checks = INPUTS | FROZEN_10B
    for path, expected in checks.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"frozen input changed: {path}")

    panel = ROOT / "private/runs/07C/panel"
    features = pd.read_csv(panel / "features.csv", dtype={"day": str})
    labels = pd.read_csv(panel / "labels.csv", dtype={"day": str})
    source_keys = pd.MultiIndex.from_tuples(
        [(day, t, side) for day in DAYS for t in grid(day)[:-1] for side in ("ask", "bid")],
        names=KEYS,
    )
    ensure_index(keyed(features), source_keys)
    truth = keyed(labels).depth_loss
    ensure_index(truth, source_keys)
    data = locked.aligned(features, labels)
    saved = keyed(pd.read_csv(ROOT / "private/runs/07-baseline/predictions.csv", dtype={"day": str}))
    preliminary = keyed(pd.read_csv(ROOT / "private/runs/10B/development/predictions.csv",
                                    dtype={"day": str}))
    inputs, scores, folds, exports = {}, {}, {}, []
    for day in DAYS:
        original = keyed(features[features.day.eq(day)])
        tables, diagnostics = {}, {}
        for case in CASES:
            meta, values, stats = build(day, case, "order_aware" if case == CLEAN else "aggregate_with_count")
            ensure_index(meta, original.index)
            verify_lag(meta, case)
            if case == CLEAN:
                pd.testing.assert_frame_equal(values, original, check_dtype=False,
                                              check_exact=False, rtol=1e-14, atol=1e-14)
                values = values[COUNT]
            tables[case.name] = meta, values
            diagnostics[case.name] = stats
        assert_alias(tables)
        clean_meta, clean_features = tables[CLEAN.name]
        for case in CASES:
            meta, values = tables[case.name]
            diagnostics[case.name]["versus_clean"] = compare_features(values, clean_features, meta, clean_meta)
            if case.phase_ms:
                aligned_meta, aligned = tables[Scenario("batch", case.period_ms).name]
                diagnostics[case.name]["versus_aligned_batch"] = compare_features(values, aligned, meta, aligned_meta)
        inputs[day] = diagnostics
        if day in DAYS[3:]:
            target = truth.xs(day, level="day", drop_level=False)
            scores[day], exports_today, folds[day] = evaluate(day, data, tables, target, saved, preliminary)
            exports.extend(exports_today)

    summary = {}
    for case in CASES:
        name = case.name
        by_date = {day: scores[day][name]["delay_harm"] for day in scores}
        known = [loss for loss in by_date.values() if loss is not None]
        leave_one_out = {}
        for omitted in scores:
            included = [loss for day, loss in by_date.items() if day != omitted and loss is not None]
            leave_one_out[omitted] = float(np.mean(included)) if included else None
        summary[name] = {"equal_date_delay_harm": float(np.mean(known)) if known else None,
                         "leave_one_date_out": leave_one_out}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        predictions = pd.concat(exports, ignore_index=True)
        if predictions.duplicated(["instrument", "model", "scenario", *KEYS]).any():
            raise ValueError("duplicate scenario predictions")
        prediction_path = stage / "paired_losses.csv"
        predictions.to_csv(prediction_path, index=False, lineterminator="\n")
        receipt = {
            "source": SOURCE | {"changes": "Full fixed-delay and batch grid with frozen clean paired scores."},
            "phase": "scheduled_hours_provisional", "model": TRAINING, "input_sha256": checks,
            "scenarios": [{"id": case.name, "kind": case.kind, "period_ms": case.period_ms,
                           "phase_ms": case.phase_ms} for case in CASES],
            "aliases": ALIAS, "input_dates": inputs, "folds": folds, "paired_by_date": scores,
            "summary": summary, "loss_rows": len(predictions), "losses_sha256": digest(prediction_path),
            "wall_s": perf_counter() - started, "cpu_s": process_time() - cpu_started,
        }
        (stage / "metrics.json").write_text(
            json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run):
        parser.error("run must be a simple identifier")
    receipt = run(RUNS / args.run)
    print(json.dumps({key: receipt[key] for key in ("loss_rows", "losses_sha256", "wall_s", "cpu_s")}))


if __name__ == "__main__":
    main()


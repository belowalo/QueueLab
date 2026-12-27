"""Run the fixed January-fit, February/March-test 06D benchmark."""
import argparse
import gzip
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from replay import COMMON, DOMAIN, ORDER, Replay

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "private" / "runs"
OUTPUT = PRIVATE / "06D"
DAYS = ("2024-01-01", "2024-02-01", "2024-03-01")
BINS = np.array([0.0, .005, .01, .02, .04, .08, .16, .32, .64, 1.0])
SCHEMAS = {"domain": DOMAIN, "exact_l2": COMMON, "exact_l3": COMMON + ORDER,
           "stale_l2": COMMON}


def native_events(path):
    with gzip.open(path, "rt", encoding="utf-8-sig") as source:
        for line in source:
            yield json.loads(line)


def sequenced_events(path):
    # The collector can deliver applicable events before the snapshot line.
    snapshots = [event for event in native_events(path) if event["type"] == "full_snapshot"]
    if len(snapshots) != 1:
        raise ValueError("expected exactly one initial snapshot")
    yield snapshots[0]
    yield from (event for event in native_events(path) if event["type"] != "full_snapshot")


def fallback(day, destination):
    sys.path.insert(0, str(ROOT / "research" / "options"))
    from order_probe import fetch
    from requests.exceptions import HTTPError, ConnectionError, Timeout

    temporary = destination.with_suffix(".part")
    with gzip.open(temporary, "wt", encoding="utf-8") as output:
        for minute in range(3):
            for attempt in range(2):
                try:
                    events = list(fetch(day, minute))
                    if not events:
                        raise ValueError("empty minute from provider")
                    break
                except (HTTPError, ConnectionError, Timeout) as error:
                    code = error.response.status_code if isinstance(error, HTTPError) else None
                    if attempt or (code is not None and code != 429 and code < 500):
                        raise
                    time.sleep(5)
            for event in events:
                output.write(json.dumps(event, separators=(",", ":")) + "\n")
            time.sleep(1)
    temporary.replace(destination)


def pick_input(day, allow_fetch, source_choice):
    name = day + ".jsonl.gz"
    shared, local = PRIVATE / "06B" / name, OUTPUT / name
    if shared.is_file() and source_choice != "local":
        return shared, "06B"
    if local.is_file() and source_choice != "shared":
        return local, "06D_fallback"
    if source_choice == "shared" or not allow_fetch:
        raise FileNotFoundError(f"no selected completed cache for {day}")
    # Recheck immediately before making any network requests.
    if shared.is_file() and source_choice == "auto":
        return shared, "06B"
    fallback(day, local)
    return local, "06D_fallback"


def compare_prefix(day, path, full):
    expected = list(full.opens.values())
    audit = []
    for limit in (1024, 4096):
        prefix = Replay(day)
        last_native = None
        events = sequenced_events(path)
        snapshot = next(events)
        prefix.process(snapshot)
        applicable = (event for event in events if event['sequence'] > snapshot['sequence'])
        for event in islice(applicable, limit):
            prefix.process(event)
            if "time" in event:
                last_native = event
        observed = list(prefix.opens.values())
        assert observed and observed == expected[:len(observed)]
        prefix_count = len(observed)
        # Substitute the real continuation with sequenced, nonresting messages.
        for index in range(8):
            prefix.process({"type": "received", "sequence": prefix.sequence + 1,
                            "time": last_native["time"], "order_id": f"synthetic-{index}"})
        assert list(prefix.opens.values()) == observed
        audit.append({"post_snapshot_prefix_events": limit, "open_rows_equal": prefix_count,
                      "replacement_messages": 8})
    return audit


def read_day(day, path, provenance):
    replay = Replay(day)
    for event in sequenced_events(path):
        replay.process(event)
    prefix = compare_prefix(day, path, replay)
    cohort = list(replay.cohort())
    counts = replay.counts
    assert counts["post_snapshot_opens"] == len(cohort) + sum(
        n for key, n in counts.items() if key.startswith("excluded_"))
    assert len(cohort) == sum(counts[key] for key in ("match_first", "cancel_first", "neither"))
    assert replay.sequence - replay.snapshot_sequence == sum(
        counts[key] for key in ("open", "received", "match", "done", "change"))
    rows, labels = zip(*cohort)
    common = np.asarray([row.common for row in rows])
    inputs = {"domain": common[:, :len(DOMAIN)], "exact_l2": common,
              "exact_l3": np.column_stack((common, [row.order for row in rows])),
              "stale_l2": np.asarray([row.stale for row in rows])}
    assert np.array_equal(inputs["exact_l3"][:, :len(COMMON)], common)
    assert np.array_equal(inputs["stale_l2"][:, len(COMMON)-4:], common[:, len(COMMON)-4:])
    assert np.array_equal(inputs["stale_l2"][:, 2:4], common[:, 2:4])
    for key, matrix in inputs.items():
        assert matrix.shape == (len(rows), len(SCHEMAS[key])) and np.isfinite(matrix).all()
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if provenance == "06B":
        manifest = json.loads(path.with_name(day + ".manifest.json").read_text(encoding="utf-8-sig"))
        with gzip.open(path, "rb") as source:
            native_digest = hashlib.file_digest(source, "sha256").hexdigest()
        if (digest, native_digest) != (manifest["gzip_sha256"], manifest["jsonl_sha256"]):
            raise ValueError("06B cache manifest digest mismatch")
    audit = {"source": provenance, "compressed_sha256": digest, "counts": dict(sorted(counts.items())),
             "first_sequenced_time_us": replay.first_time,
             "last_in_window_time_us": replay.coverage, "prefix_checks": prefix,
             "stale_rows_with_changed_book_features": int(np.any(inputs["stale_l2"] != common, axis=1).sum())}
    companion = path.with_name(day + ".audit.json")
    if provenance == "06B" and companion.is_file():
        with companion.open(encoding="utf-8-sig") as source:
            independent = json.load(source)
        companion_counts = independent["counts"]
        for kind in ("open", "match", "done", "change", "received"):
            assert counts[kind] == companion_counts[kind]
        companion_ids = (set(independent["unresolved"]) | set(independent["role_switch_histories"])
                         | {issue["order_id"] for issue in independent["issues"]})
        if companion_ids != replay.suspect:
            raise ValueError("unresolved-history disagreement with 06B audit")
        audit["companion_audit"] = {"event_totals_match": True, "flagged_id_sets_match": True,
                                    "visible_priority_disagreements": len(independent["visible_priority_issues"])}
    cases = path.with_name(day + ".cases.json")
    if provenance == "06B" and cases.is_file():
        with cases.open(encoding="utf-8-sig") as source:
            case_ids = {case["order_id"] for case in json.load(source)}
        if case_ids != replay.suspect:
            raise ValueError("unresolved-history disagreement with 06B cases")
        audit["companion_case_ids_match"] = True
    return inputs, np.asarray(labels), audit


def score(labels, predicted):
    bucket = np.searchsorted(BINS[1:-1], predicted, side="right")
    reliability = []
    for index in range(len(BINS) - 1):
        selected = bucket == index
        if selected.any():
            reliability.append({"lower": BINS[index], "upper": BINS[index + 1],
                                "n": int(selected.sum()), "mean": float(predicted[selected].mean()),
                                "observed": float(labels[selected].mean())})
    bias = float(predicted.mean() - labels.mean())
    return {"brier": brier_score_loss(labels, predicted),
            "ap": average_precision_score(labels, predicted),
            "mean_predicted": float(predicted.mean()), "mean_minus_observed": bias,
            "fixed_bin_ece": sum(bin["n"] * abs(bin["mean"] - bin["observed"])
                                 for bin in reliability) / len(labels),
            "reliability": reliability}


def fit(x, y):
    estimator = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=500, tol=1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(x, y)
    scaler = estimator.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, x.mean(axis=0), atol=1e-12)
    assert scaler.n_samples_seen_ == len(y)
    return estimator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--source", choices=("auto", "shared", "local"), default="auto")
    args = parser.parse_args()
    started = time.perf_counter()
    datasets = {}
    for day in DAYS:
        path, provenance = pick_input(day, args.fetch_missing, args.source)
        datasets[day] = read_day(day, path, provenance)
        print(f"{day} replay and prefix checks passed ({provenance})", flush=True)
    train_x, train_y, _ = datasets[DAYS[0]]
    with threadpool_limits(limits=2):
        models = {name: fit(train_x[name], train_y) for name in SCHEMAS}
        results = {}
        for day, (x, y, audit) in datasets.items():
            predictions = {"constant": np.full(len(y), train_y.mean())}
            predictions.update({name: model.predict_proba(x[name])[:, 1] for name, model in models.items()})
            scores = {name: score(y, p) for name, p in predictions.items()}
            results[day] = {"audit": audit, "prevalence": float(y.mean()), "scores": scores,
                            "l3_minus_l2_brier": scores["exact_l3"]["brier"] - scores["exact_l2"]["brier"],
                            "l3_minus_l2_ap": scores["exact_l3"]["ap"] - scores["exact_l2"]["ap"]}
    pending_audit = any(not (audit.get("companion_audit") and audit.get("companion_case_ids_match"))
                        for _, _, audit in datasets.values())
    result = {"exploratory": True, "provisional_pending_06B_audit": pending_audit,
              "train": DAYS[0], "evaluation": DAYS[1:],
              "feature_schemas": SCHEMAS, "dates": results,
              "versions": {"python": sys.version.split()[0], **{package: version(package)
                           for package in ("numpy", "scikit-learn", "requests", "threadpoolctl")}},
              "model_iterations": {key: int(model[-1].n_iter_[0]) for key, model in models.items()},
              "wall_seconds": time.perf_counter() - started}
    temporary = OUTPUT / "benchmark.json.part"
    temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUTPUT / "benchmark.json")


if __name__ == "__main__":
    main()





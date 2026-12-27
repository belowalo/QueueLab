"""12A chronological dry run. Reads only historical design code and generated fixtures."""
import argparse
import csv
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from threadpoolctl import threadpool_info
from fixtures import ROOT, fixture_design, partitions
from ladder import fit_ladder, json_digest
from scoring import score_ladder

RUN = ROOT / "private/runs/12A"
METHOD = {
    "author": "Adam Marszałek", "year": 2023, "title": "WSELOB-2017", "edition": "Mendeley Data V1",
    "doi": "https://doi.org/10.17632/3g4mhdp899.1", "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Generated features and targets exercise the Warsaw protocol. No source observations transformed.",
}
CODE = (
    "coordination/Warsaw.md", "coordination/decisions/five.md",
    "research/09C/preregistration-draft.md", "research/09C/split_plan.json", "research/09C/validate_split.py",
    "research/10A/paired_eval.py", "research/10A/draft_models.py", "research/10D/protocol-supplement-v0.1.md",
    "src/queuelab/warsaw_targets/__init__.py",
    "research/12A/fixtures.py", "research/12A/ladder.py", "research/12A/scoring.py", "research/12A/dry_run.py",
)


def digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")


def write_predictions(path, rows):
    names = ("instrument", "session", "t_ns", "side", "model", "scenario", "probability_kind",
             "probability", "unavailable_reason")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names)
        writer.writerows((*r.key, r.stream.model, r.stream.scenario, r.stream.probability_kind,
                          r.probability, r.unavailable_reason) for r in rows)


def execute(output, starts, held_shift):
    start_wall, start_cpu = perf_counter(), process_time()
    inputs = {name: digest(ROOT / name) for name in CODE}
    design = fixture_design(starts)
    blocks = partitions(design, held_shift=held_shift)
    fixture_wall = perf_counter() - start_wall
    fitted = fit_ladder(design, blocks["train"], blocks["tune"], blocks["calibrate"])
    forecast_wall, forecast_cpu = perf_counter(), process_time()
    prediction = fitted.predict(blocks["holdout"].features)
    prediction_wall = perf_counter() - forecast_wall
    prediction_cpu = process_time() - forecast_cpu
    loaded = [{key: value for key, value in pool.items() if key != "filepath"} for pool in threadpool_info()]
    if not loaded or any(pool["num_threads"] != 1 for pool in loaded):
        raise RuntimeError("Expected one thread in each loaded numerical pool")
    if inputs != {name: digest(ROOT / name) for name in CODE}:
        raise RuntimeError("A protocol or code input changed during the run")

    output.mkdir(exist_ok=False)
    write_json(output / "fit.json", fitted.fit_manifest)
    write_predictions(output / "predictions.csv", prediction)
    sealed = {name: digest(output / name) for name in ("fit.json", "predictions.csv")}
    write_json(output / "prediction_receipt.json", {
        "method_reference": METHOD, "scope": "generated fixtures only",
        "artifacts_sha256": sealed, "instrument": design.roster("holdout")[0].instrument,
        "role": "synthetic_holdout", "held_roster_sha256": json_digest(design.roster("holdout")),
    })
    score_wall, score_cpu = perf_counter(), process_time()
    scores = score_ladder(design, blocks["holdout"].outcomes, prediction)
    write_json(output / "scores.json", {
        "method_reference": METHOD, "scope": "synthetic dry run only", "contrasts": scores,
    })
    if sealed != {name: digest(output / name) for name in sealed}:
        raise RuntimeError("Scoring changed a pinned artifact")
    runtime = {
        "fixture_wall_seconds": fixture_wall, **fitted.timings,
        "prediction": {"wall_seconds": prediction_wall, "cpu_seconds": prediction_cpu},
        "scoring_and_intervals": {"wall_seconds": perf_counter() - score_wall, "cpu_seconds": process_time() - score_cpu},
        "until_scored_wall_seconds": perf_counter() - start_wall,
        "until_scored_cpu_seconds": process_time() - start_cpu,
    }
    names = ("fit.json", "predictions.csv", "prediction_receipt.json", "scores.json")
    runtime_platform = {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: metadata.version(name) for name in
                     ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl", "tzdata")},
        "numerical_pools": loaded,
    }
    write_json(output / "manifest.json", {
        "method_reference": METHOD, "scope": "generated fixtures only",
        "starts_per_date_fixture": starts, "keys_per_date_fixture": starts * 2,
        "minimum_rows_per_date_fixture": design.minimum_rows, "held_shift": held_shift,
        "fixed_synthetic_slots": design.slots,
        "input_sha256": inputs, "output_sha256": {name: digest(output / name) for name in names},
        "environment": runtime_platform,
    })
    write_json(output / "timing.json", runtime)
    primary = scores["study1_primary"]
    print("Fictional slots scored", len(primary["daily"]), "of", len(design.held_days))
    print("Shared C", fitted.logistic.selected_c, "synthetic primary Brier gain", primary["equal_date_brier_gain"])
    print("Measured wall seconds until scored", round(runtime["until_scored_wall_seconds"], 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dry-run", help="Fresh output directory within private/runs/12A")
    parser.add_argument("--starts", default=24, type=int)
    parser.add_argument("--held-shift", default=0., type=float, choices=(0., 3.))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use a simple directory name")
    output = RUN / args.name
    if output.exists():
        parser.error("Choose a fresh output directory")
    execute(output, args.starts, args.held_shift)


if __name__ == "__main__":
    main()

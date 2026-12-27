"""Run the bounded 09A numerical matrix and enforce the frozen archive gate.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Changes are private numerical refits and keyed score comparisons.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from compare import (PROBABILITY_ATOL, brier_gains, compare_probabilities, compare_scores,
                     digest, indexed_rows, probabilities, verify_saved_scores)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "private/runs/09A"
ORIGINAL = ROOT / "private/runs/07-baseline"
PANEL = ROOT / "private/runs/07C/panel"
C = ROOT / "private/runs/08C"
DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
EXPECTED = {
    "research/options/warsaw_baseline.py": "cdfcf74d3dfed18ccae68eb6366ce6220be9ea79ad4ecabaf6029c10fd74a0e7",
    "private/runs/07-baseline/predictions.csv": "97676c94c23908d905c79675a49cb0d88eebab9a3cf22427695910cd9198be84",
    "private/runs/07-baseline/metrics.json": "39658ebcc62e6db7d3ac1c25db51646ce135eecc77b0568d893b5cc0ab807f42",
    "private/runs/07C/panel/features.csv": "1d6f287e9e2749ed6b95bc8550d3e8e78edfcf2547c0cd97f096b23de45088d6",
    "private/runs/07C/panel/labels.csv": "d05da70bc454546dcc34ce27ca1326a0d207f9c46eb2b62ddbe0de3c36f039de",
    "private/runs/07C/panel/manifest.json": "b2453729cdc9217cbb0ce67f4de9a0541542fde60eb91a694f12ece097f0243e",
    "private/runs/08C/results/predictions.csv": "9c5c3f23033adeb70d38098a989354134c8356c39baa26051536331130cb8a08",
    "private/runs/08C/results/metrics.json": "a93af5eb0174019bc590e9af80b5eaffc1b14de9fdd71504f37aee56aa9f9bda",
}
CASES = {
    "reference": (1, 1), "repeat": (1, 1), "blas2": (2, 1), "omp2": (1, 2),
    "threads2": (2, 2), "roundtrip": (1, 1), "permutation": (1, 1), "tighter_lbfgs": (1, 1),
}
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
OVERLAP = {"aggregate_with_count": "count", "order_aware": "full"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs():
    found = {relative: digest(ROOT / relative) for relative in EXPECTED}
    changes = [name for name in found if found[name] != EXPECTED[name]]
    if changes:
        raise ValueError(f"Changed locked files: {changes}")
    for filename in ("predictions.csv", "metrics.json"):
        if digest(C / "repeat" / filename) != digest(C / "results" / filename):
            raise ValueError("The saved 08C runs no longer agree")
    return found


def restrict_views(prediction, names):
    return {key: {name: values[name] for name in names} for key, values in prediction.items()}


def restrict_scores(score, names):
    return {key: values for key, values in score.items() if key[1] in names}


def launch(name, directory):
    blas, omp = CASES[name]
    env = os.environ.copy()
    env.update({variable: str(blas) for variable in BLAS_ENV})
    env.update(OMP_NUM_THREADS=str(omp), OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONHASHSEED="1")
    worker = Path(__file__).with_name("worker.py")
    command = [sys.executable, "-B", str(worker), name, f"{directory.name}/{name}"]
    with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def stage_changes(reference, candidate):
    a, b = (item["solver"] for item in (reference, candidate))
    if len(a) != len(b):
        raise ValueError("Unpaired solver runs")
    return {
        "oriented_hash_equal": reference["stages"]["oriented_data"] == candidate["stages"]["oriented_data"],
        "changed_matrix_fits": [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x["matrix"] != y["matrix"]],
        "changed_target_fits": [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x["target"] != y["target"]],
        "changed_coefficient_fits": [i for i, (x, y) in enumerate(zip(a, b, strict=True))
                                     if x["coefficients_intercept"] != y["coefficients_intercept"]],
        "changed_iteration_fits": [i for i, (x, y) in enumerate(zip(a, b, strict=True))
                                   if x["iterations"] != y["iterations"]],
    }


def run_matrix(directory):
    inputs_before = verify_inputs()
    manifest = read_json(PANEL / "manifest.json")
    labels = {key: row["depth_loss"] for key, row in indexed_rows(PANEL / "labels.csv").items()}
    archived = probabilities(ORIGINAL / "predictions.csv")
    historical = probabilities(C / "results/predictions.csv", OVERLAP)
    if len(labels) != 7200 or tuple(sorted({key[0] for key in labels})) != DAYS or len(archived) != 3600:
        raise ValueError("Unexpected locked development coverage")
    archived_score, archived_check = verify_saved_scores(archived, labels, read_json(ORIGINAL / "metrics.json"))
    historical_score, historical_check = verify_saved_scores(
        historical, labels, read_json(C / "results/metrics.json"), from_08c=True
    )
    archive_vs_08c = compare_probabilities(restrict_views(archived, OVERLAP), historical)
    result = {
        "source": manifest["source"],
        "changes": "Read-only keyed comparison, bounded platform probes and native chronological refits.",
        "locked_sha256": inputs_before, "archive_vs_08C": archive_vs_08c,
        "archived_metrics_recomputed": archived_check, "08C_metrics_recomputed": historical_check,
        "08C_archive_metric_differences": compare_scores(restrict_scores(archived_score, OVERLAP), historical_score),
        "archive_gains": brier_gains(archived_score), "cases": {},
    }
    for name in CASES:
        launch(name, directory)
        produced = directory / name
        candidate = probabilities(produced / "predictions.csv")
        worker = read_json(produced / "worker.json")
        scores, check = verify_saved_scores(candidate, labels, read_json(produced / "metrics.json"))
        if name == "reference":
            ref_prediction, ref_worker, ref_scores = candidate, worker, scores
        compared = compare_probabilities(archived, candidate)
        same = compare_probabilities(ref_prediction, candidate)
        result["cases"][name] = {
            "outputs_sha256": worker["outputs_sha256"],
            "wall_seconds": worker["wall_seconds"], "stage_changes_vs_reference": stage_changes(ref_worker, worker),
            "vs_archive": compared, "vs_reference": same,
            "vs_08C_overlap": compare_probabilities(historical, restrict_views(candidate, OVERLAP)),
            "metrics_recomputed": check, "metrics_vs_archive": compare_scores(archived_score, scores),
            "metrics_vs_reference": compare_scores(ref_scores, scores),
            "gains": brier_gains(scores), "parse_comparison": worker["parse_comparison"],
        }
        print(f"{name:16} archive={compared['max_abs']:.12g} reference={same['max_abs']:.12g}"
              f" archive_gate={'PASS' if compared['passes'] else 'FAIL'}", flush=True)
    repeated = result["cases"]["repeat"]
    if not repeated["vs_reference"]["passes"] or repeated["outputs_sha256"] != ref_worker["outputs_sha256"]:
        raise ValueError("Locally locked baseline failed exact repeatability")
    if verify_inputs() != inputs_before:
        raise ValueError("Locked input changed during the run")
    result["local_exact_repeatability"] = True
    result["historic_08C_archive_gate"] = "PASS" if archive_vs_08c["passes"] else "FAIL"
    result["reference_archive_gate"] = "PASS" if result["cases"]["reference"]["vs_archive"]["passes"] else "FAIL"
    (directory / "environment.json").write_text(json.dumps(ref_worker["environment"], indent=2) + "\n", encoding="utf-8")
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="matrix", help="Fresh directory name within private/runs/09A")
    parser.add_argument("--check-archive", action="store_true", help="Enforce 1e-12 against the saved reference run")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name must be a simple directory name")
    directory = RUN / args.name
    if args.check_archive:
        verify_inputs()
        observed = compare_probabilities(
            probabilities(ORIGINAL / "predictions.csv"),
            probabilities(directory / "reference/predictions.csv"),
        )
        print(f"Archive parity: max {observed['max_abs']:.12g}, tolerance {PROBABILITY_ATOL:.12g}")
        return 0 if observed["passes"] else 1
    directory.mkdir(exist_ok=False)
    run_matrix(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

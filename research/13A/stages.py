"""Study 1 generated-only adapter. Separate commands fit, predict and consume one claim.

Method reference Adam Marszałek (2023), WSELOB-2017 V1, CC BY 4.0
https://doi.org/10.17632/3g4mhdp899.1 https://creativecommons.org/licenses/by/4.0/
Changes: generated design vectors, paired calibrated refits and keyed Brier parity.
"""
from contextlib import closing, contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from math import isclose
from pathlib import Path
from time import perf_counter
import argparse
import os
import sys

from runtime import (ROOT, BASE, COUNT_FIELDS, EXTRA_FIELDS, Features, Key, Forecast,
                     FixtureDesign, Outcome, Partition, InterceptCalibrator, ROLES,
                     PRIMARY, check_pools, fitting_block, fit_reference_pair, gate,
                     peak_bytes, score_pair)
import numpy as np
from scipy.special import expit

STUDY = 1
ARMS = gate.ARMS[STUDY]
INPUT = "source"
CASE = "paired"
require = gate.require
CODE = ("research/12D/gate.py", "research/12D/fixture.py", "research/12A/ladder.py",
        "research/12A/scoring.py", "research/12A/fixtures.py", "research/10A/draft_models.py",
        "research/10A/paired_eval.py", "research/13A/runtime.py", "research/13A/stages.py",
        "src/queuelab/warsaw_targets/__init__.py")


def code_hashes():
    return {name: gate.digest((ROOT / name).read_bytes()) for name in CODE}


def put(path, obj):
    data = gate.encode(obj)
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    return gate.digest(data)


def pinned(path, pin):
    data = gate.checked_read(path)
    require(gate.digest(data) == pin, f"Stage pin mismatch: {path.name}")
    return gate.decode(data)


def compact():
    """Project 12D's exact generated schedule into the existing 12A row adapters."""
    split = gate.Split()
    roster = tuple(tuple(Key(*k) for k in gate.fixture_schedule(split, STUDY, role, gate.SOURCES[:1]))
                   for role in ROLES)
    from validate_split import fixture_calendar
    # 12A's held_days property slices positions 92..151. Keep the original 60-slot
    # calendar for chronology, but score only the first two dates without intervals.
    return FixtureDesign(2, tuple(fixture_calendar()), roster, (2, 2, 2, 2), 3)


def vector(key, token):
    """Expand the gate's integer token deterministically, independent of outcomes."""
    seed = int(gate.digest(gate.encode(["generated-13a", key, token]))[:16], 16)
    x = np.random.default_rng(seed).normal(size=114)
    x[0] = int(key.side == "ask")
    x[8] = np.nan if token % 3 == 0 else x[8]
    return Features(key, tuple(x[:44]), tuple(x[44:]))


def prepare(root):
    gate.init(root)
    # Use 12D's own unmodified source producer and source_view. This source case
    # is never scored. Its canned probabilities are never used as fitted outputs.
    spec = spec_from_file_location("fixture12d", ROOT / "research/12D/fixture.py")
    producer = module_from_spec(spec)
    sys.modules["gate"] = gate
    try:
        spec.loader.exec_module(producer)
    finally:
        sys.modules.pop("gate")
    source_pin = producer.make(root, INPUT, STUDY)
    _, ledger, refs, _ = gate.manifest_for(root, INPUT, source_pin)
    final = root / CASE
    final.mkdir()
    # Producer writes a separate canonical label artifact before fitting. No
    # fitting/prediction function ever reads either case's labels.
    known = [k for i, k in enumerate(compact().roster("holdout")) if i != 1]
    labels = [{"key": k, "label": i % 2} for i, k in enumerate(known)]
    label_pin = put(final / "labels.json", labels)
    require(refs["labels.json"]["sha256"] == label_pin, "Producer label pin mismatch")
    return put(root / "input.json", {"source": source_pin, "ledger": ledger, "code": code_hashes()})


def inputs(root, pin):
    stage = pinned(root / "input.json", pin)
    require(stage["code"] == code_hashes(), "Adapter or dependency changed")
    study, ledger, refs, fetch = gate.manifest_for(root, INPUT, stage["source"])
    require(study == STUDY and ledger == stage["ledger"], "Wrong source lab or study")
    with closing(gate.connect(root)) as db:
        require(gate.identity(db) == ledger, "Ledger identity mismatch")
    return stage, refs, fetch


def fit_native(root, pin):
    stage, refs, _ = inputs(root, pin)
    design = compact()
    blocks = []
    lineage = {}
    for role in gate.SOURCE_ROLES:
        source = gate.source_view(root, INPUT, stage["source"], STUDY, role, ARMS[0])
        keys = [Key(*row["key"]) for row in source]
        rows = tuple(vector(key, i) for i, key in enumerate(keys))
        labels = tuple(Outcome(key, row["content"]) for key, row in zip(keys, source, strict=True))
        fold, features, _ = fitting_block(design, Partition(role, rows, labels), role)
        blocks.append((fold, features))
        lineage[role] = gate.digest(gate.encode([o.key for o in fold.outcomes]))
    pair = fit_reference_pair(*(block[0] for block in blocks), tuple(x for _, xs in blocks for x in xs))
    return pair, lineage


def fit(root, pin):
    pair, used = fit_native(root, pin)
    parameters = {}
    for arm, pipeline, calibration in zip(ARMS, pair.models, pair.calibrators, strict=True):
        impute, scale, estimator = [step for _, step in pipeline.steps]
        parameters[arm] = {
            "median": impute.statistics_.tolist(), "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(), "coef": estimator.coef_[0].tolist(),
            "bias": float(estimator.intercept_[0]), "offset": calibration.intercept,
        }
    return put(root / "fit.json", {"input": pin, "shared_c": pair.selected_c,
                                   "fit_keys": used, "parameters": parameters})


def frozen_values(features, params):
    result = {}
    for arm, width in zip(ARMS, (len(COUNT_FIELDS), len(COUNT_FIELDS) + len(EXTRA_FIELDS)), strict=True):
        spec = params[arm]
        values = np.array([(r.count + r.extras)[:width] for r in features], dtype=float)
        filled = np.where(np.isnan(values), spec["median"], values)
        standardized = (filled - spec["mean"]) / spec["scale"]
        raw = expit(standardized @ np.asarray(spec["coef"]) + spec["bias"])
        result[arm] = InterceptCalibrator(spec["offset"]).transform(raw)
    return result


def predict(root, pin):
    model = pinned(root / "fit.json", pin)
    stage, refs, fetch = inputs(root, model["input"])
    require(not gate.audit(root), "Prediction stage closed")
    folder = gate.checked_dir(root / CASE)
    retained = ["plan.json", "coverage.json", "features.json", *(r + ".json" for r in gate.SOURCE_ROLES)]
    for name in retained:
        raw = fetch(name)
        put(folder / name, raw)
    features = fetch("features.json")
    coverage = fetch("coverage.json")
    scheduled = list(compact().roster("holdout"))
    require(gate.artifact_keys(coverage) == scheduled, "Unexpected scheduled roster")
    known = [k for k, r in zip(scheduled, coverage, strict=True) if r["reason"] is None]
    require(gate.artifact_keys(features) == known, "Incomplete masked inputs")
    require(all(row["last_event_ns"] < key.t_ns for row, key in zip(features, known, strict=True)),
            "Forecast input breaches prefix")
    encoded = [vector(key, row["values"][0]) for key, row in zip(known, features, strict=True)]
    values = frozen_values(encoded, model["parameters"])
    dependencies = {role: refs[role + ".json"]["sha256"] for role in gate.SOURCE_ROLES}
    models = {}
    predictions = {}
    for arm in ARMS:
        coefficient = int(gate.digest(gate.encode([pin, arm, model["parameters"][arm]])), 16)
        descriptor = {"study": STUDY, "arm": arm, "coefficient": coefficient,
                      "dependencies": dependencies, "fit_keys": model["fit_keys"]}
        models[arm] = descriptor
        predictions[arm] = {
            "study": STUDY, "scenario": arm, "model": gate.digest(gate.encode(descriptor)),
            "features": refs["features.json"]["sha256"], "coverage": refs["coverage.json"]["sha256"],
            "rows": [{"key": k, "p": float(p)} for k, p in zip(known, values[arm], strict=True)],
        }
    inventory = {name: refs[name] for name in (*retained, "labels.json")}
    for name, content in (("models.json", models), ("predictions.json", predictions)):
        put(folder / name, content)
        inventory[name] = gate.record(gate.encode(content))
    release = {"scope": "fictional-only", "study": STUDY, "artifacts": inventory, "ledger": stage["ledger"]}
    release_pin = put(folder / "release.json", release)
    gate.load(root, CASE, release_pin)
    return put(root / "forecast.json", {"fit": pin, "release": release_pin, "refs": inventory})


@contextmanager
def observe_verified_label_read(root):
    """Tee the one real gate read into memory, after a durable claim only."""
    original = gate.checked_read
    captured = []

    def observe(path):
        if path.name == "labels.json":
            require(path == root / CASE / "labels.json" and not captured, "Unexpected label read")
            claims = gate.audit(root)
            require(len(claims) == 1 and claims[0]["state"] == "claimed", "No committed claim")
            data = original(path)
            captured.append(data)
            return data
        return original(path)

    gate.checked_read = observe
    try:
        yield captured
    finally:
        gate.checked_read = original


def score(root, pin):
    receipt = pinned(root / "forecast.json", pin)
    frozen = pinned(root / "fit.json", receipt["fit"])
    stage, source_refs, _ = inputs(root, frozen["input"])
    study, ledger, refs, predictions, mask, fetch = gate.load(root, CASE, receipt["release"])
    require(study == 1 and ledger == stage["ledger"] and refs == receipt["refs"], "Release mismatch")
    require(all(refs[k] == v for k, v in source_refs.items() if k not in ("models.json", "predictions.json")),
            "Changed underlying scope")
    for arm, descriptor in fetch("models.json").items():
        commitment = int(gate.digest(gate.encode([receipt["fit"], arm, frozen["parameters"][arm]])), 16)
        require(descriptor["coefficient"] == commitment, "Wrong fitted parameters")
    coverage = fetch("coverage.json")
    with observe_verified_label_read(root) as captured:
        result = gate.score(root, CASE, receipt["release"])
    require(len(captured) == 1 and gate.audit(root)[0]["receipt"] == result, "Unverified label pass")
    labels = {Key(*row["key"]): row["label"] for row in gate.decode(captured[0])}
    outcomes = [Outcome(Key(*r["key"]), labels.get(Key(*r["key"])), unknown_reason=r["reason"]) for r in coverage]
    arms = []
    for arm, stream in zip(ARMS, PRIMARY, strict=True):
        probs = {Key(*row["key"]): row["p"] for row in predictions[arm]["rows"]}
        arms.append([Forecast(row.key, stream, probs.get(row.key), row.unknown_reason) for row in outcomes])
    replay = score_pair(compact(), outcomes, *arms)
    for arm, role in zip(ARMS, ("reference", "candidate"), strict=True):
        require(isclose(result["brier"][arm], replay["equal_date_scores"][role]["brier"],
                        abs_tol=1e-15, rel_tol=0), "Arm parity error")
    error = abs(result["difference"] - replay["equal_date_brier_gain"])
    require(error <= 1e-15, "Paired sign or gain mismatch")
    return put(root / "report.json", {
        "generated_only": True, "trusted_forecast": pin, "label_file_opens": len(captured),
        "gate": result, "paired_12a": replay, "absolute_gain_error": error,
    })


def run(stage, name, pin=None):
    require(gate.NAME.fullmatch(name), "Invalid lab identifier")
    root = gate.checked_dir(BASE) / name
    if stage == "prepare":
        root.mkdir()
    root = gate.checked_dir(root)
    wall = perf_counter()
    result = prepare(root) if stage == "prepare" else {"fit": fit, "predict": predict, "score": score}[stage](root, pin)
    put(root / (stage + "-timing.json"), {"wall_seconds": perf_counter() - wall, "peak_bytes": peak_bytes(),
                                          "pools": check_pools(), "output_pin": result})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "predict", "score"))
    parser.add_argument("name")
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.stage != "prepare" and not args.pin:
        parser.error("An independently carried previous-stage digest is required")
    try:
        print(run(args.stage, args.name, args.pin))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Rejected: {exc}\n")

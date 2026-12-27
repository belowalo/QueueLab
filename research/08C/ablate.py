"""Frozen six-session 08C feature diagnostics. See design.md.

Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Changes: side reflection, chronological models, training-block permutations and scores.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/options"))
from warsaw_baseline import DAYS, KEY, VIEWS, aligned, orient, report
from queuelab.warsaw_targets import grid

PANEL = ROOT / "private/runs/07C/panel"
ORIGINAL = ROOT / "private/runs/07-baseline"
RUN = ROOT / "private/runs/08C"
DESIGN = Path(__file__).with_name("design.md")
COUNT = ("is_ask", *VIEWS["aggregate_with_count"])
FULL = ("is_ask", *VIEWS["order_aware"])
EXTRAS = tuple(col for col in FULL if col not in COUNT)
GROUPS = {
    "composition": tuple(col for col in EXTRAS if col.endswith(("_concentration", "_largest_share"))),
    "unknown_age": tuple(col for col in EXTRAS if col.endswith("_age_unknown_count")),
    "age_values": tuple(col for col in EXTRAS if col.endswith(("_age_min_s", "_age_median_s", "_age_max_s", "_age_mean_s"))),
}
SEEDS = (1702, 1703, 1704)
BLOCK_ROWS = 40
TREE = dict(n_estimators=128, max_depth=3, min_samples_leaf=40, max_features=None,
            bootstrap=True, criterion="gini", random_state=1702, n_jobs=1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def block_order(days, seed, block_rows=BLOCK_ROWS):
    """Return a within-date row permutation retaining consecutive paired blocks."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(days))
    for day in sorted(set(days)):
        rows = np.flatnonzero(days == day)
        if len(rows) % block_rows:
            raise ValueError(f"Incomplete placebo blocks on {day}")
        blocks = rows.reshape(-1, block_rows)
        order[rows] = blocks[rng.permutation(len(blocks))].ravel()
    return order


def paired_gain(truth, reference, candidate):
    truth = np.asarray(truth)
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if truth.ndim != 1 or truth.shape != reference.shape or truth.shape != candidate.shape:
        raise ValueError("Paired score needs aligned one-dimensional arrays")
    return float(np.mean((truth - reference)**2 - (truth - candidate)**2))


def read_panel():
    manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
    for name in ("features.csv", "labels.csv"):
        if digest(PANEL / name) != manifest["file_sha256"][name]:
            raise ValueError(f"Changed input: {name}")
    features = pd.read_csv(PANEL / "features.csv", dtype={"day": str})
    labels = pd.read_csv(PANEL / "labels.csv", dtype={"day": str})
    for table in (features, labels):
        keys = set(table.loc[:, list(KEY)].itertuples(index=False, name=None))
        expected = {(day, t, side) for day in DAYS for t in grid(day)[:-1] for side in ("bid", "ask")}
        if len(keys) != len(table) or keys != expected:
            raise ValueError("Input differs from frozen paired schedule")
    data = aligned(features, labels)
    pd.testing.assert_frame_equal(data, aligned(features, labels.sample(frac=1, random_state=41)))
    if not data.depth_loss.isin([0, 1]).all() or len(data) != len(features):
        raise ValueError("Frozen 07 baseline requires all 7,200 binary labels")
    return manifest, data


def score(train, y_train, held, truth, columns, *, c=1, tree=False):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if tree:
        estimator = RandomForestClassifier(**TREE)
        fit = make_pipeline(imputer, estimator)
    else:
        estimator = LogisticRegression(C=c, max_iter=2000, solver="lbfgs")
        fit = make_pipeline(imputer, StandardScaler(), estimator)
    fit.fit(train.loc[:, list(columns)], y_train)
    probabilities = fit.predict_proba(held.loc[:, list(columns)])[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction coverage incomplete")
    metrics = report(truth, probabilities)
    metrics.update(
        n=len(probabilities), feature_count=len(columns),
        mean_prediction=float(probabilities.mean()),
        calibration_gap=float(probabilities.mean() - truth.mean()),
        dead_columns=int(train.loc[:, list(columns)].isna().all().sum()),
        train_missing_by_column=train.loc[:, list(columns)].isna().sum().to_dict(),
        held_missing_by_column=held.loc[:, list(columns)].isna().sum().to_dict(),
    )
    if tree:
        depths = [t.get_depth() for t in estimator.estimators_]
        leaves = [t.get_n_leaves() for t in estimator.estimators_]
        metrics.update(tree_max_depth=int(max(depths)), tree_total_leaves=int(sum(leaves)), trees=len(leaves))
    else:
        coef = dict(zip(columns, estimator.coef_[0], strict=True))
        metrics.update(iterations=int(estimator.n_iter_[0]), coefficient_l2=float(np.linalg.norm(estimator.coef_)),
                       extras_l2=float(np.linalg.norm([coef[col] for col in EXTRAS if col in coef])))
        if metrics["iterations"] >= 2000:
            raise ValueError("Logistic regression exhausted iteration budget")
    return probabilities, metrics


def run_fold(data, x, y, day):
    previous_days = DAYS[:DAYS.index(day)]
    before = data.day.lt(day).to_numpy()
    held_rows = data.day.eq(day).to_numpy()
    held, truth = x.loc[held_rows], y[held_rows]
    predictions = data.loc[held_rows, list(KEY)].copy()
    metrics, contrasts = {}, {}

    def fit(name, columns, train_rows=before, *, c=1, tree=False, placebo=None):
        train = x.loc[train_rows].copy()
        if placebo is not None:
            ordering = block_order(data.day.to_numpy()[train_rows], placebo)
            train.loc[:, list(EXTRAS)] = train.loc[:, list(EXTRAS)].to_numpy()[ordering]
        predictions[name], metrics[name] = score(
            train, y[train_rows], held, truth, columns, c=c, tree=tree,
        )

    def contrast(name, reference, candidate):
        contrasts[name] = paired_gain(truth, predictions[reference], predictions[candidate])

    fit("count", COUNT)
    fit("full", FULL)
    contrast("full_C1", "count", "full")
    for name, columns in GROUPS.items():
        fit(name, COUNT + columns)
        contrast(name, "count", name)
    for label, options in (("C001", {"c": 0.01}), ("forest", {"tree": True})):
        fit(f"count_{label}", COUNT, **options)
        fit(f"full_{label}", FULL, **options)
        contrast(label, f"count_{label}", f"full_{label}")
    for seed in SEEDS:
        label = f"placebo_{seed}"
        fit(label, FULL, placebo=seed)
        contrast(label, "count", label)
    contrasts["placebo_mean"] = float(np.mean([contrasts[f"placebo_{seed}"] for seed in SEEDS]))

    sensitivity = {}
    for k in range(1, len(previous_days) + 1):
        train_rows = data.day.isin(previous_days[:k]).to_numpy()
        count_name, full_name = "count", "full"
        if k < len(previous_days):
            count_name, full_name = f"count_k{k}", f"full_k{k}"
            fit(count_name, COUNT, train_rows)
            fit(full_name, FULL, train_rows)
        sensitivity[str(k)] = dict(
            training=int(train_rows.sum()), count_brier=metrics[count_name]["brier"],
            full_brier=metrics[full_name]["brier"],
            gain=paired_gain(truth, predictions[count_name], predictions[full_name]),
        )
    return predictions, dict(
        training=int(before.sum()), training_prevalence=float(y[before].mean()),
        n=len(truth), positives=int(truth.sum()), prevalence=float(truth.mean()),
        metrics=metrics, contrasts=contrasts, prefix_sensitivity=sensitivity,
    )


def match_baseline(predictions, original):
    expected = original.loc[:, [*KEY, "aggregate_with_count", "order_aware"]]
    actual = predictions.loc[:, [*KEY, "count", "full"]]
    expected = expected.sort_values(list(KEY)).reset_index(drop=True)
    actual = actual.sort_values(list(KEY)).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual.loc[:, list(KEY)], expected.loc[:, list(KEY)])
    delta = np.abs(actual.loc[:, ["count", "full"]].to_numpy() -
                   expected.loc[:, ["aggregate_with_count", "order_aware"]].to_numpy())
    return float(delta.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="results", choices=("results", "repeat"))
    output = RUN / parser.parse_args().name
    if output.exists():
        raise FileExistsError(output)
    with threadpool_limits(limits=1):
        manifest, data = read_panel()
        x = orient(data)
        y = data.depth_loss.to_numpy(dtype=int)
        folds, predictions = {}, []
        for day in DAYS[3:]:
            rows, folds[day] = run_fold(data, x, y, day)
            predictions.append(rows)
        all_predictions = pd.concat(predictions)
        pools = {pool["internal_api"]: pool["num_threads"] for pool in threadpool_info()}
        if any(n != 1 for n in pools.values()):
            raise ValueError("Expected single-thread native pools")
        original = pd.read_csv(ORIGINAL / "predictions.csv", dtype={"day": str})
        delta = match_baseline(all_predictions, original)
    result = dict(
        source=manifest["source"] | {"changes": __doc__.split("Changes: ")[-1].strip()},
        panel_input_sha256=manifest["file_sha256"], design_sha256=digest(DESIGN),
        original_sha256={name: digest(ORIGINAL / name) for name in ("predictions.csv", "metrics.json")},
        original_max_prediction_delta=delta, original_within_predeclared_tolerance=delta <= 1e-12,
        libraries=dict(numpy=np.__version__, pandas=pd.__version__,
                                                            sklearn=sklearn.__version__, native_threads=pools),
        feature_columns=dict(count=COUNT, full=FULL, groups=GROUPS),
        folds=folds, mean_gain={
            key: float(np.mean([fold["contrasts"][key] for fold in folds.values()]))
            for key in next(iter(folds.values()))["contrasts"]
        },
    )
    RUN.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        all_predictions.to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
        result["predictions_sha256"] = digest(stage / "predictions.csv")
        (stage / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        stage.rename(output)
    print(json.dumps(result["mean_gain"], indent=2))


if __name__ == "__main__":
    main()

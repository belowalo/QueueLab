"""Synthetic integration of the 09C logistic and descriptive forest ladders."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum
import sys
from time import perf_counter, process_time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from fixtures import ROOT, ROLES, FixtureDesign, Partition, fixture_design
from draft_models import (Fold, date_weights, feature_matrix, fit_intercept,
                          fit_reference_pair, make_predictions)
from paired_eval import Key, Prediction, index, validate_outcome

sys.path.insert(0, str(ROOT / "src"))
from queuelab.warsaw_targets import VIEWS

COUNT_FIELDS = ("is_ask", *VIEWS["aggregate_with_count"])
EXTRA_FIELDS = VIEWS["order_aware"][len(VIEWS["aggregate_with_count"]):]
LOGISTIC_NAMES = ("logistic_count", "logistic_full")
FOREST_NAMES = ("forest_count", "forest_full")
MODEL_NAMES = (*LOGISTIC_NAMES, *FOREST_NAMES, "train_prevalence")
FOREST_CONFIG = {
    "n_estimators": 128, "max_depth": 3, "min_samples_leaf": 40,
    "max_features": None, "bootstrap": True, "criterion": "gini", "random_state": 1702, "n_jobs": 1,
}


@dataclass(frozen=True)
class Stream:
    model: str
    scenario: str
    probability_kind: str


@dataclass(frozen=True)
class Forecast:
    key: Key
    stream: Stream
    probability: float | None
    unavailable_reason: str | None = None


def array_digest(array):
    values = np.asarray(array)
    if values.dtype.kind not in "biuf":
        raise TypeError("Numeric arrays only")
    canonical = values.astype(values.dtype.newbyteorder("<"), copy=False)
    head = json.dumps([canonical.dtype.str, canonical.shape], separators=(",", ":")).encode("ascii")
    return sha256(head + b"\n" + canonical.tobytes(order="C")).hexdigest()


def json_digest(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def verify_design(design):
    if not isinstance(design, FixtureDesign) or design != fixture_design(design.starts):
        raise ValueError("Use the generated 09C slot design")


def check_features(rows, allowed):
    records = index(rows, "features")
    if records.keys() - allowed:
        raise ValueError("Unexpected feature key outside the role")
    for key, record in records.items():
        if len(record.count) != len(COUNT_FIELDS) or len(record.extras) != len(EXTRA_FIELDS):
            raise ValueError("Feature widths differ from the 09C allowlist")
        if record.count[0] != int(key.side == "ask"):
            raise ValueError("Side covariate disagrees with the key")
    return records


def fitting_block(design, partition, expected_role):
    if not isinstance(partition, Partition) or partition.role != expected_role:
        raise ValueError(f"Expected {expected_role} partition")
    roster = set(design.roster(expected_role))
    outcomes = index(partition.outcomes, "fitting outcomes")
    if outcomes.keys() != roster:
        raise ValueError("Incomplete or unexpected fitting outcome roster")
    features = check_features(partition.features, roster)
    known = Counter()
    for key, row in outcomes.items():
        validate_outcome(row)
        if row.depth_loss is not None:
            known[key.session] += 1
            if key not in features:
                raise ValueError("Known fitting outcome lacks a feature row")
    usable_dates = {day for day, n in known.items() if n >= design.minimum_rows}
    if len(usable_dates) < design.minimum_dates[ROLES.index(expected_role)]:
        raise ValueError(f"Usable date floor failed in {expected_role}")
    keys = sorted(k for k in roster if k.session in usable_dates and outcomes[k].depth_loss is not None)
    if {outcomes[k].depth_loss for k in keys} != {0, 1}:
        raise ValueError(f"Both pooled labels are required in {expected_role}")
    return Fold(expected_role, tuple(outcomes[k] for k in keys)), tuple(features[k] for k in keys), known


def model_manifest(model, calibrator, values):
    imputer = model.named_steps["simpleimputer"]
    missing = np.isnan(values).sum(axis=0)
    entry = {
        "columns": values.shape[1], "nonempty_columns": int((missing < len(values)).sum()),
        "missing_cells": int(missing.sum()), "missing_by_column": missing.tolist(),
        "imputer_sha256": array_digest(imputer.statistics_),
        "intercept_calibration": calibrator.intercept,
    }
    if "logisticregression" in model.named_steps:
        scaler = model.named_steps["standardscaler"]
        estimator = model.named_steps["logisticregression"]
        entry.update(
            scale_sha256=array_digest(scaler.scale_), center_sha256=array_digest(scaler.mean_),
            coefficient_sha256=array_digest(estimator.coef_), intercept_sha256=array_digest(estimator.intercept_),
            standardized_coefficient_norm=float(np.linalg.norm(estimator.coef_)),
            solver_iterations=estimator.n_iter_.tolist(),
        )
    else:
        estimator = model.named_steps["randomforestclassifier"]
        trees = [tree.tree_ for tree in estimator.estimators_]
        entry.update(
            trees=len(trees), max_observed_depth=int(max(tree.max_depth for tree in trees)),
            leaves=int(sum(tree.n_leaves for tree in trees)),
            tree_sha256=json_digest([
                [array_digest(getattr(tree, name)) for name in
                 ("children_left", "children_right", "feature", "threshold", "value")]
                for tree in trees
            ]),
        )
    return entry


@dataclass(frozen=True)
class FittedLadder:
    design: FixtureDesign
    logistic: object
    forests: tuple
    forest_calibrators: tuple
    train_prevalence: float
    fit_manifest: dict
    timings: dict

    def predict(self, rows, *, scenario="clean"):
        """Held-key feature-only application with explicit unavailable rows."""
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("Scenario must be a nonempty string")
        roster = self.design.roster("holdout")
        records = check_features(rows, set(roster))
        keys = sorted(records)
        model_outputs = {}
        if keys:
            data = tuple(records[key] for key in keys)
            logistic_predictions = self.logistic.predict(data)
            model_outputs.update({name: logistic_predictions[arm]
                                  for name, arm in zip(LOGISTIC_NAMES, ("count", "full"), strict=True)})
            x = feature_matrix(records, keys)
            for name, model, values, calibration in zip(
                FOREST_NAMES, self.forests, x, self.forest_calibrators, strict=True
            ):
                raw = model.predict_proba(values)[:, 1]
                model_outputs[name] = {
                    "raw": make_predictions(keys, raw),
                    "calibrated": make_predictions(keys, calibration.transform(raw)),
                }
        else:
            model_outputs = {name: {"raw": (), "calibrated": ()} for name in (*LOGISTIC_NAMES, *FOREST_NAMES)}
        model_outputs["train_prevalence"] = {"raw": make_predictions(keys, [self.train_prevalence] * len(keys))}
        forecasts = []
        for model, streams in model_outputs.items():
            for kind, predictions in streams.items():
                stream = Stream(model, scenario, kind)
                available = {p.key: p.probability for p in predictions}
                for key in roster:
                    probability = available.get(key)
                    forecasts.append(Forecast(key, stream, probability,
                                              None if probability is not None else "fixture_feature_unavailable"))
        return tuple(forecasts)


def fit_ladder(design, train, tune, calibration):
    """Fit six logistic candidates and two forests; four offsets on calibration only."""
    verify_design(design)
    timing = {}

    def timed(name, operation):
        wall, cpu = perf_counter(), process_time()
        value = operation()
        timing[name] = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}
        return value

    train, tune, calibration = timed("role_validation", lambda: tuple(
        fitting_block(design, block, role)
        for block, role in zip((train, tune, calibration), ROLES[:3], strict=True)
    ))
    train_fold, train_features, _ = train
    tune_fold, tune_features, _ = tune
    calibration_fold, calibration_features, _ = calibration
    logistic_pair = timed("logistic_shared_tuning_and_calibration", lambda: fit_reference_pair(
        train_fold, tune_fold, calibration_fold, train_features + tune_features + calibration_features
    ))
    train_keys = [row.key for row in train_fold.outcomes]
    cal_keys = [row.key for row in calibration_fold.outcomes]
    x_train = feature_matrix(index(train_features, "training"), train_keys)
    x_cal = feature_matrix(index(calibration_features, "calibration"), cal_keys)
    target = np.array([row.depth_loss for row in train_fold.outcomes])
    weights = date_weights(train_keys)

    def fit_forests():
        return tuple(
            make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          RandomForestClassifier(**FOREST_CONFIG))
            .fit(values, target, randomforestclassifier__sample_weight=weights)
            for values in x_train
        )

    forests = timed("forest_fits", fit_forests)
    forest_calibrators = timed("forest_calibration", lambda: tuple(
        fit_intercept(calibration_fold, make_predictions(cal_keys, model.predict_proba(values)[:, 1]))
        for model, values in zip(forests, x_cal, strict=True)
    ))
    prevalence = fsum(float(w * y) for w, y in zip(weights, target, strict=True)) / fsum(weights)
    arms = dict(zip(LOGISTIC_NAMES, (model_manifest(m, c, x) for m, c, x in zip(
        logistic_pair.models, logistic_pair.calibrators, x_train, strict=True
    )), strict=True))
    arms.update(dict(zip(FOREST_NAMES, (model_manifest(m, c, x) for m, c, x in zip(
        forests, forest_calibrators, x_train, strict=True
    )), strict=True)))
    fitted = {
        "selected_shared_c": logistic_pair.selected_c, "joint_tune_brier": logistic_pair.tuning_brier,
        "forest_config": FOREST_CONFIG, "train_weights_sha256": array_digest(weights),
        "train_weight_sum": float(weights.sum()), "train_prevalence": prevalence,
        "features": {"count": COUNT_FIELDS, "extras": EXTRA_FIELDS},
        "role_support": {
            fold.role: {
                "usable_sessions": sorted({row.key.session for row in fold.outcomes}),
                "scheduled_sessions": len(design.roster(fold.role)) // (2 * design.starts),
                "fit_keys": len(fold.outcomes), "positives": sum(row.depth_loss for row in fold.outcomes),
                "known_per_session": dict(known), "keys_sha256": json_digest([row.key for row in fold.outcomes]),
            } for fold, _, known in (train, tune, calibration)
        },
        "arms": arms, "fit_counts": {"logistic_candidates": 6, "forests": 2, "offsets": 4},
    }
    fitted["frozen_parameters_sha256"] = json_digest(fitted)
    return FittedLadder(design, logistic_pair, forests, forest_calibrators, prevalence, fitted, timing)


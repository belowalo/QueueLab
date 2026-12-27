"""Draft-compatible chronological logistic pair and intercept calibration.

The 10A runner exercises these fitting functions on synthetic folds only.
Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Changes are shared tuning and split-isolated calibration.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paired_eval import Key, Outcome, Prediction, index, validate_outcome, validate_prediction

STEP_NS = 30_000_000_000
CLIP = 1e-6
CANDIDATE_C = (.01, .1, 1.)
TUNE_TOLERANCE = 1e-8


@dataclass(frozen=True)
class Fold:
    role: str
    outcomes: tuple[Outcome, ...]


@dataclass(frozen=True)
class Features:
    key: Key
    count: tuple[float | None, ...]
    extras: tuple[float | None, ...]


@dataclass(frozen=True)
class InterceptCalibrator:
    intercept: float

    def transform(self, raw_probabilities):
        values = np.asarray(raw_probabilities, dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Calibrator needs finite probabilities in [0, 1]")
        return expit(logit(np.clip(values, CLIP, 1 - CLIP)) + self.intercept)


def date_weights(keys):
    count = Counter(key.session for key in keys)
    if not count:
        raise ValueError("Empty fold")
    weight = len(keys) / len(count)
    return np.array([weight / count[key.session] for key in keys])


def known_fold(fold, expected_role):
    if fold.role != expected_role:
        raise ValueError(f"Expected {expected_role} role, got {fold.role}")
    outcomes = index(fold.outcomes, fold.role)
    if not outcomes or len({k.instrument for k in outcomes}) != 1:
        raise ValueError("Expected one instrument and nonempty fold")
    for row in outcomes.values():
        validate_outcome(row)
        if row.depth_loss is None:
            raise ValueError("Supply only common eligible keys to fit blocks")
    return outcomes


def fit_intercept(calibration, raw):
    """Fit one logit offset on the explicit calibrate role only."""
    observed = known_fold(calibration, "calibrate")
    predictions = index(raw, "calibration forecasts")
    if predictions.keys() != observed.keys():
        raise ValueError("Unpaired calibration keys")
    keys = sorted(observed)
    for key in keys:
        validate_prediction(predictions[key])
        if predictions[key].probability is None:
            raise ValueError("Calibration probability unavailable")
    y = np.array([observed[key].depth_loss for key in keys])
    if set(y) != {0, 1}:
        raise ValueError("Calibration requires both labels")
    p = np.array([predictions[key].probability for key in keys])
    z = logit(np.clip(p, CLIP, 1 - CLIP))
    w = date_weights(keys)
    intercept = brentq(lambda value: np.dot(w, expit(z + value) - y), -64., 64., xtol=1e-14)
    return InterceptCalibrator(float(intercept))


def feature_matrix(records, keys):
    count = np.asarray([records[key].count for key in keys], dtype=float)
    extras = np.asarray([records[key].extras for key in keys], dtype=float)
    if count.ndim != 2 or extras.ndim != 2 or not count.shape[1] or not extras.shape[1]:
        raise ValueError("Need fixed-width count and composition features")
    if np.isinf(count).any() or np.isinf(extras).any():
        raise ValueError("Feature infinities are invalid")
    return count, np.column_stack([count, extras])


def logistic(c=1.):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(),
                         LogisticRegression(C=c, solver="lbfgs", penalty="l2", max_iter=2000,
                                            fit_intercept=True, class_weight=None))


def average_date_brier(keys, labels, p):
    groups = defaultdict(list)
    for key, y, probability in zip(keys, labels, p, strict=True):
        groups[key.session].append((y - probability) ** 2)
    return fsum(fsum(losses) / len(losses) for losses in groups.values()) / len(groups)


def make_predictions(keys, p):
    return tuple(Prediction(key, float(prob)) for key, prob in zip(keys, p, strict=True))


@dataclass(frozen=True)
class FrozenPair:
    selected_c: float
    tuning_brier: dict
    models: tuple
    calibrators: tuple[InterceptCalibrator, InterceptCalibrator]
    latest_calibration_end_ns: int
    fitting_sessions: frozenset[str]
    widths: tuple[int, int]

    def predict(self, rows):
        records = index(rows, "evaluation features")
        keys = sorted(records)
        if not keys or any(key.session in self.fitting_sessions
                           or key.t_ns - STEP_NS <= self.latest_calibration_end_ns for key in keys):
            raise ValueError("Evaluation keys overlap or precede fitting windows")
        x = feature_matrix(records, keys)
        if tuple(a.shape[1] for a in x) != self.widths:
            raise ValueError("Evaluation feature width differs from fit")
        result = {}
        for arm, model, values, cal in zip(("count", "full"), self.models, x, self.calibrators, strict=True):
            raw = model.predict_proba(values)[:, 1]
            result[arm] = {
                "raw": make_predictions(keys, raw),
                "calibrated": make_predictions(keys, cal.transform(raw)),
            }
        return result


def fit_reference_pair(train, tune, calibration, rows):
    """Fit train-only models, choose one C on tune, then calibrate by role."""
    parts = tuple(known_fold(block, role) for block, role in
                  zip((train, tune, calibration), ("train", "tune", "calibrate"), strict=True))
    keys = tuple(sorted(part) for part in parts)
    all_keys = set().union(*parts)
    if len({key.instrument for key in all_keys}) != 1:
        raise ValueError("Both models must share one source instrument")
    sessions = tuple({key.session for key in block} for block in keys)
    for (left, left_dates), (right, right_dates) in zip(zip(keys, sessions), zip(keys[1:], sessions[1:])):
        if max(left_dates) >= min(right_dates):
            raise ValueError("Roles overlap or are out of chronological order")
        if max(key.t_ns for key in left) + STEP_NS >= min(key.t_ns for key in right) - STEP_NS:
            raise ValueError("Fitting role feature/outcome windows overlap")
    records = index(rows, "fitting features")
    if records.keys() != all_keys:
        raise ValueError("Fitting features must match only train/tune/calibrate keys")
    x_train, x_tune, x_cal = (feature_matrix(records, block) for block in keys)
    widths = tuple(a.shape[1] for a in x_train)
    if any(tuple(a.shape[1] for a in x) != widths for x in (x_tune, x_cal)):
        raise ValueError("Fitting blocks have different feature widths")
    y_train, y_tune, y_cal = (np.array([part[key].depth_loss for key in block])
                              for part, block in zip(parts, keys, strict=True))
    if any(set(y) != {0, 1} for y in (y_train, y_tune, y_cal)):
        raise ValueError("Each pooled fitting role requires both classes")
    weights = date_weights(keys[0])
    tuning = {}
    candidates = {}
    for c in CANDIDATE_C:
        models = tuple(logistic(c).fit(values, y_train, logisticregression__sample_weight=weights)
                       for values in x_train)
        if any(model.steps[-1][1].n_iter_.max() >= 2000 for model in models):
            raise ValueError("A logistic candidate reached its iteration cap")
        arm_loss = [average_date_brier(keys[1], y_tune, model.predict_proba(values)[:, 1])
                    for model, values in zip(models, x_tune, strict=True)]
        tuning[c] = fsum(arm_loss) / 2
        candidates[c] = models
    selected = min(c for c, value in tuning.items() if value <= min(tuning.values()) + TUNE_TOLERANCE)
    models = candidates[selected]
    cal = tuple(fit_intercept(calibration, make_predictions(keys[2], model.predict_proba(values)[:, 1]))
                for model, values in zip(models, x_cal, strict=True))
    return FrozenPair(selected, tuning, models, cal, max(key.t_ns for key in keys[2]) + STEP_NS,
                      frozenset().union(*sessions), widths)


def training_block_placebo(train, rows, seed, *, times_per_block=20):
    """Swap whole extras blocks jointly on train dates, keeping all keys fixed."""
    observations = known_fold(train, "train")
    records = index(rows, "placebo features")
    if records.keys() != observations.keys():
        raise ValueError("Placebo must contain only the training keys")
    if times_per_block < 1:
        raise ValueError("Need a positive placebo block length")
    by_session = defaultdict(list)
    for key in sorted(records):
        by_session[key.session].append(key)
    generator = np.random.default_rng(seed)
    result = []
    for keys in by_session.values():
        times = sorted({key.t_ns for key in keys})
        if (
            len(keys) != 2 * len(times) or len(times) % times_per_block
            or any(b - a != STEP_NS for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Placebo requires complete adjacent paired-side blocks")
        width = 2 * times_per_block
        blocks = [keys[i:i + width] for i in range(0, len(keys), width)]
        shuffled = [key for j in generator.permutation(len(blocks)) for key in blocks[j]]
        result.extend(Features(key, records[key].count, records[donor].extras)
                      for key, donor in zip(keys, shuffled, strict=True))
    return tuple(result)

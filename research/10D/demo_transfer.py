"""Execute Study 5 on generated fixtures only, with no input file interface.

Method reference: Adam Marszałek (2023), WSELOB-2017 V1,
https://doi.org/10.17632/3g4mhdp899.1, CC BY 4.0
https://creativecommons.org/licenses/by/4.0/. Adapted feature/scoring concepts.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from transfer_split import ARMS, SOURCES, STEP, TARGET, AccessGate, Row, Split


C_VALUES = (0.01, 0.1, 1.0)
CLIP = 1e-6


def digest(item):
    payload = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def fixture_rows(split, role):
    stocks = (TARGET,) if role == "holdout" else SOURCES
    for i, stock in enumerate(stocks):
        for j, day in enumerate(split.roles[role]):
            if ((role == "train" and stock == "SYNTH-KGHM" and j == 3)
                    or (role == "holdout" and j == 8)):
                continue  # Deliberate missing sessions retain their ordinal slots.
            seed = int(digest((stock, day))[:16], 16)
            rng = np.random.default_rng(seed)
            latent = rng.normal(size=(1200, 5))
            draws = rng.random(1200)
            for k, key in enumerate(split.grid(stock, day, role)):
                z, q, flow, imbalance, count = map(float, latent[k])
                side = int(key[-1] == "bid")
                x = (
                    abs(z) + i / 5, math.log1p(max(0, round(70 + 17 * q + 8 * i))),
                    math.copysign(math.log1p(abs(15 * flow)), flow), math.tanh(imbalance),
                    math.log1p(max(1, round(7 + 2 * count))), side,
                )
                eligible = k % 101 != 0
                if role == "holdout" or not eligible:
                    label = None
                else:
                    p = expit(-1.2 + 0.40 * x[0] - (0.38 + 0.20 * i) * x[1] + 0.31 * x[2] + 0.38 * x[3] + 0.34 * x[4])
                    label = int(draws[k] < p)
                if k % 229 == 0:
                    x = (*x[:2], float("nan"), *x[3:])
                yield Row(key, key[2] - 1, key[2] + STEP, x, label, eligible)


def select(usable, dates, stocks):
    return [row for stock in stocks for day in dates for row in usable[stock, day]]


def equal_size(usable, dates):
    """Match PEKAO's counts per source date and side, without using labels."""
    result = []
    for date_index, day in enumerate(dates):
        for side_index, side in enumerate(("ask", "bid")):
            pools = [[row for row in usable[stock, day] if row.key[-1] == side] for stock in SOURCES]
            size = len(pools[0])
            quota, remainder = divmod(size, len(SOURCES))
            offset = (date_index + side_index) % len(SOURCES)
            for index, pool in enumerate(pools):
                take = quota + int((index - offset) % len(SOURCES) < remainder)
                if take == 0 or len(pool) < take:
                    raise ValueError("Size-match source/date/side quota failed")
                result.extend(sorted(pool, key=lambda row: (digest((17, row.key)), row.key))[:take])
    return result


def row_weights(rows):
    counts = {}
    dates = {}
    for row in rows:
        stock, day, *_ = row.key
        counts[stock, day] = counts.get((stock, day), 0) + 1
        dates.setdefault(stock, set()).add(day)
    weights = np.array([
        1 / (len(dates) * len(dates[row.key[0]]) * counts[row.key[:2]])
        for row in rows
    ])
    return weights / weights.mean()


def validate_source(split, rows, role, stocks):
    keys = set()
    labels = set()
    for row in rows:
        split.authorize(*row.key[:2], role)
        if row.key[0] not in stocks or row.key in keys or not row.eligible or row.label not in (0, 1):
            raise ValueError("Unsafe source role, key, or label at model entry")
        keys.add(row.key)
        labels.add(row.label)
    if labels != {0, 1}:
        raise ValueError(f"Insufficient class support in {role}")


@dataclass
class Transform:
    median: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x, weights):
        medians = []
        for column in x[:, :-1].T:
            keep = np.isfinite(column)
            values, weight = column[keep], weights[keep]
            if not len(values):
                raise ValueError("Entire source feature missing")
            order = np.argsort(values, kind="stable")
            mid = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
            medians.append(values[order[mid]])
        median = np.array([*medians, 0.0])
        imputed = np.where(np.isnan(x), median, x)
        center = np.average(imputed, weights=weights, axis=0)
        scale = np.sqrt(np.average((imputed - center) ** 2, weights=weights, axis=0))
        center[-1], scale[-1] = 0.0, 1.0
        return cls(median, center, np.where(scale == 0, 1, scale))

    def apply(self, x):
        return (np.where(np.isnan(x), self.median, x) - self.center) / self.scale


@dataclass
class Model:
    transform: Transform
    classifier: LogisticRegression
    train_key_hash: str
    offset: float = 0.0
    calibration_key_hash: str = ""

    def probabilities(self, x, calibrated=False):
        raw = self.classifier.predict_proba(self.transform.apply(x))[:, 1]
        return expit(logit(np.clip(raw, CLIP, 1 - CLIP)) + self.offset) if calibrated else raw

    def lock_digest(self):
        return digest({
            "C": self.classifier.C, "coef": self.classifier.coef_.tolist(),
            "intercept": self.classifier.intercept_.tolist(), "offset": self.offset,
            "median": self.transform.median.tolist(), "center": self.transform.center.tolist(),
            "scale": self.transform.scale.tolist(), "train_keys": self.train_key_hash,
            "calibration_keys": self.calibration_key_hash,
        })


def fit(split, rows, stocks, choices, reference_mass):
    validate_source(split, rows, "train", stocks)
    x = np.array([row.features for row in rows])
    y = np.array([row.label for row in rows])
    weights = row_weights(rows)
    transform = Transform.fit(x, weights)
    z = transform.apply(x)
    keys = digest(sorted(row.key for row in rows))
    solver_weights = weights * (reference_mass / len(rows))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return [
            Model(transform, LogisticRegression(C=c, solver="lbfgs", max_iter=2000).fit(z, y, sample_weight=solver_weights), keys)
            for c in choices
        ]


def choose(split, models, rows, stocks):
    validate_source(split, rows, "tune", stocks)
    x = np.array([row.features for row in rows])
    y = np.array([row.label for row in rows])
    weights = row_weights(rows)
    scores = [float(np.average((m.probabilities(x) - y) ** 2, weights=weights)) for m in models]
    best = min(scores)
    return next(model for model, score in zip(models, scores, strict=True) if score <= best + 1e-8), scores


def calibrate(split, model, rows, stocks):
    validate_source(split, rows, "calibrate", stocks)
    x = np.array([row.features for row in rows])
    y = np.array([row.label for row in rows])
    weights = row_weights(rows)
    logits = logit(np.clip(model.probabilities(x), CLIP, 1 - CLIP))
    lo, hi = -40.0, 40.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if np.dot(weights, expit(logits + mid) - y) > 0:
            hi = mid
        else:
            lo = mid
    model.offset = (lo + hi) / 2
    model.calibration_key_hash = digest(sorted(row.key for row in rows))


def target_truth(rows):
    rng = np.random.default_rng(39028)
    labels = {}
    for row in rows:
        spread, size, flow, imbalance, count, _ = row.features
        flow = flow if math.isfinite(flow) else 0
        probability = expit(-1.2 + 0.40 * spread - 0.68 * size + 0.31 * flow + 0.38 * imbalance + 0.34 * count)
        labels[row.key] = int(rng.random() < probability)
    return labels


def interval(slot_values, length):
    rng = np.random.default_rng(91703)
    samples = rng.integers(0, 60, size=(20_000, 60 // length, 1))
    indices = (samples + np.arange(length)) % 60
    blocks = slot_values[indices.reshape(-1, 60)]
    counts = np.isfinite(blocks).sum(axis=1)
    valid = counts > 0
    replicates = list(np.nansum(blocks[valid], axis=1) / counts[valid])
    empty_draws = int((~valid).sum())
    while len(replicates) < 20_000:
        draw = rng.integers(0, 60, size=(60 // length, 1))
        sample = slot_values[((draw + np.arange(length)) % 60).ravel()]
        if np.isfinite(sample).any():
            replicates.append(float(np.nanmean(sample)))
        else:
            empty_draws += 1
    return {
        "interval": np.quantile(replicates, [0.00625, 0.99375]).tolist(),
        "empty_draws": empty_draws,
    }


def score(split, rows, by_arm, labels):
    keys = [row.key for row in rows]
    if labels.keys() != set(keys) or any(type(y) is not int or y not in (0, 1) for y in labels.values()):
        raise ValueError("Target label keys or values do not match frozen predictions")
    outcomes = np.array([labels[key] for key in keys])
    days = np.array([key[1] for key in keys])
    present = set(days)
    available = [day for day in split.roles["holdout"] if day in present]
    by_date = {day: days == day for day in available}
    weights = row_weights(rows)
    losses, summaries = {}, {}
    for arm in ARMS:
        probability = np.array([by_arm[arm][key] for key in keys])
        squared = (probability - outcomes) ** 2
        losses[arm] = {day: float(squared[mask].mean()) for day, mask in by_date.items()}
        bins = np.minimum((10 * probability).astype(int), 9)
        reliability = []
        for b in range(10):
            mask = bins == b
            reliability.append({
                "bin": b, "n": int(mask.sum()),
                "mean_probability": float(np.average(probability[mask], weights=weights[mask])) if mask.any() else None,
                "fraction_positive": float(np.average(outcomes[mask], weights=weights[mask])) if mask.any() else None,
            })
        summaries[arm] = {
            "brier": float(np.mean(list(losses[arm].values()))),
            "mean_prediction_minus_prevalence": float(np.average(probability - outcomes, weights=weights)),
            "reliability": reliability,
        }
    slots = np.array([losses["pekao"][d] - losses["four"][d] if d in by_date else np.nan for d in split.roles["holdout"]])
    known = slots[np.isfinite(slots)]
    leave_one_out = (known.sum() - known) / (len(known) - 1)
    return {
        "scored_rows": len(keys), "usable_target_dates": len(available),
        "prevalence": float(np.average(outcomes, weights=weights)), "arms": summaries,
        "pekao_minus_four": float(known.mean()),
        "leave_one_out_range": [float(leave_one_out.min()), float(leave_one_out.max())],
        "five_slot": interval(slots, 5), "ten_slot": interval(slots, 10),
        "pekao_minus_size_matched": summaries["pekao"]["brier"] - summaries["size_matched"]["brier"],
        "date_scores": losses,
    }


def run():
    split = Split()
    gate = AccessGate(split)
    produce = lambda role: fixture_rows(split, role)
    train, train_dates = gate.source_batch("train", produce)
    pools = {
        "pekao": select(train, train_dates, SOURCES[:1]),
        "four": select(train, train_dates, SOURCES),
        "size_matched": equal_size(train, train_dates),
    }
    stocks = {"pekao": SOURCES[:1], "four": SOURCES, "size_matched": SOURCES}
    reference_mass = len(pools["pekao"])
    candidates = {arm: fit(split, pools[arm], stocks[arm], C_VALUES, reference_mass) for arm in ARMS[:2]}
    tune, tune_dates = gate.source_batch("tune", produce)
    chosen = {arm: choose(split, candidates[arm], select(tune, tune_dates, stocks[arm]), stocks[arm]) for arm in ARMS[:2]}
    models = {arm: pair[0] for arm, pair in chosen.items()}
    models["size_matched"] = fit(
        split, pools["size_matched"], SOURCES, (models["four"].classifier.C,), reference_mass,
    )[0]
    cal, cal_dates = gate.source_batch("calibrate", produce)
    for arm, model in models.items():
        calibrate(split, model, select(cal, cal_dates, stocks[arm]), stocks[arm])
    digests = {arm: model.lock_digest() for arm, model in models.items()}
    gate.lock_models(digests)
    target, dates = gate.target_batch(produce)
    target_rows = select(target, dates, (TARGET,))
    x = np.array([row.features for row in target_rows])
    raw = {arm: model.probabilities(x) for arm, model in models.items()}
    by_arm = {
        arm: dict(zip((row.key for row in target_rows), model.probabilities(x, calibrated=True), strict=True))
        for arm, model in models.items()
    }
    if digests != {arm: model.lock_digest() for arm, model in models.items()}:
        raise ValueError("Frozen model changed during target prediction")
    keys = sorted(row.key for row in target_rows)
    gate.lock_predictions(by_arm)
    labels = gate.target_labels(lambda: target_truth(target_rows))
    y = np.array([labels[row.key] for row in target_rows])
    weights = row_weights(target_rows)
    return {
        "synthetic_only": True, "authorization": "none",
        "model_hashes": digests, "score_key_hash": digest(keys),
        "prediction_hash": digest([(key, [float(by_arm[arm][key]) for arm in ARMS]) for key in keys]),
        "train_rows": {arm: len(rows) for arm, rows in pools.items()},
        "solver_weight_total_each_arm": reference_mass,
        "common_source_dates": dict(zip(("train", "tune", "calibrate"), map(len, (train_dates, tune_dates, cal_dates)))),
        "tune_key_hashes": {
            arm: digest(sorted(row.key for row in select(tune, tune_dates, stocks[arm]))) for arm in ARMS[:2]
        },
        "tuning_scores": {arm: pair[1] for arm, pair in chosen.items()},
        "regularization": {arm: m.classifier.C for arm, m in models.items()},
        "raw_brier": {arm: float(np.average((p - y) ** 2, weights=weights)) for arm, p in raw.items()},
        **score(split, target_rows, by_arm, labels),
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if any(lib["num_threads"] != 1 for lib in threadpool_info()):
            raise RuntimeError("Expected single-thread native libraries")
        print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))

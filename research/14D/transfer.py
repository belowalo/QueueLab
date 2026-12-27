"""13D Study 5 adapter, generated ordinals and synthetic inputs only.

Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Adapted feature
normalization, source fitting and date pairing to generated fixtures only.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research" / folder) for folder in ("10D", "12A", "13D", "10A")]
import check_protocol as policy
import demo_transfer as prior
from transfer_split import ARMS, DAILY, MIN_ROWS, SOURCES, TARGET, AccessGate, Split
from ladder import COUNT_FIELDS, Forecast, Stream
from paired_eval import Key, Outcome
from scoring import score_pair
from fixtures import ROLES


def check_plan():
    plan = policy.read(policy.PLAN)
    pin = policy.validate(plan)
    if pin != "a5ffc970655e085ef96fe5224b8bc1a2c6755e44760f5ed9567b06f402252a9d":
        raise ValueError("13D reference drift")
    if tuple("SYNTH-" + s for s in plan["transfer"]["sources"]) != SOURCES or TARGET != "SYNTH-" + plan["transfer"]["target"]:
        raise ValueError("Transfer identity mismatch")
    return pin


def normalize(book, ask_flags):
    """Raw generated 12A count schema -> own/opposite slots, side last for 10D."""
    if set(book) != set(COUNT_FIELDS[1:]):
        raise ValueError("Unexpected count feature allowlist")
    ask = np.asarray(ask_flags)
    if ask.ndim != 1 or not np.isin(ask, [0, 1]).all():
        raise ValueError("Bad side")
    ask = ask.astype(bool)
    if any(np.shape(v) != ask.shape or np.isinf(v).any() for v in book.values()):
        raise ValueError("Invalid numeric input")
    anchor = np.where(ask, book["ask_1_price"], book["bid_1_price"])
    if np.any(~np.isfinite(anchor) | (anchor <= 0)) or np.any(book["spread"] <= 0):
        raise ValueError("Invalid own-best reference or spread")
    direction = np.where(ask, -1, 1)
    columns = []
    for name in COUNT_FIELDS[1:]:
        if name == "spread":
            value = 10_000 * book[name] / anchor
        elif name.startswith("imbalance_"):
            value = direction * book[name]
        else:
            side, _, suffix = name.partition("_")
            opposite = "ask" if side == "bid" else "bid"
            value = np.where(ask, book[opposite + "_" + suffix], book[name])
            if name.endswith("_price"):
                value = direction * 10_000 * (value - anchor) / anchor
            elif name.endswith("_net_flow"):
                value = np.sign(value) * np.log1p(np.abs(value))
            elif name.endswith(("_size", "_count")):
                if (value < 0).any():
                    raise ValueError("Negative size or count")
                value = np.log1p(value)
            else:
                raise ValueError("Unknown aggregate field")
        columns.append(value)
    return np.column_stack([*columns, ask])


def fixture_matrix(rows):
    """Lift six generated 10D coordinates to a deterministic fictional five-level view."""
    spread, size, flow, imb, count, _ = np.asarray([row.features for row in rows]).T
    ask = np.fromiter((row.key[-1] == "ask" for row in rows), dtype=bool)
    bid = np.full(len(rows), 100_000.0)
    spread = np.rint(spread * 10) + 1
    book = {"spread": spread, "imbalance_l1": imb, "imbalance_l5": imb * 0.8}
    for side, sign in (("bid", 1), ("ask", -1)):
        for rank in range(1, 6):
            prefix = f"{side}_{rank}_"
            book[prefix + "price"] = bid + (spread if side == "ask" else 0) - sign * (rank - 1)
            book[prefix + "size"] = np.maximum(1, np.rint(np.expm1(size) * (1 + sign * imb) + rank))
            book[prefix + "net_flow"] = np.sign(flow) * np.rint(np.expm1(abs(flow))) * sign * rank
            book[prefix + "count"] = np.minimum(book[prefix + "size"], np.rint(np.expm1(count)) + rank)
    return normalize(book, ask)


def check_quota(reference, sample):
    """Verify the side/date size control without consulting outcomes."""
    quotas = Counter((r.key[1], r.key[-1]) for r in reference)
    selected = Counter((r.key[1], r.key[-1]) for r in sample)
    if quotas != selected or len({r.key for r in sample}) != len(sample):
        raise ValueError("Invalid matched roster")
    return prior.digest(sorted(quotas.items()))


def mass(rows, total=1.0):
    by_slice = Counter(row.key[:2] for row in rows)
    stocks = {s for s, _ in by_slice}
    dates = {d for _, d in by_slice}
    if (stocks not in ({SOURCES[0]}, set(SOURCES)) or len(by_slice) != len(stocks) * len(dates)
            or not np.isfinite(total) or total <= 0):
        raise ValueError("Missing source slices or target contamination")
    return np.asarray([total / (len(stocks) * len(dates) * by_slice[r.key[:2]]) for r in rows])


def fit_candidates(split, rows, stocks, choices, reference_mass):
    prior.validate_source(split, rows, "train", stocks)
    if not rows or reference_mass <= 0:
        raise ValueError("Missing reference fit mass")
    weights = mass(rows, reference_mass)
    x = fixture_matrix(rows)
    transform = prior.Transform.fit(x, weights)
    constant = np.ptp(np.where(np.isnan(x), transform.median, x), axis=0) == 0
    transform.scale[constant] = 1
    z = transform.apply(x)
    labels = np.array([row.label for row in rows])
    key_hash = prior.digest(sorted(row.key for row in rows))
    models = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for c in choices:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, penalty="l2", fit_intercept=True)
            clf.fit(z, labels, sample_weight=weights)
            models.append(prior.Model(transform, clf, key_hash))
    return models


def select_candidate(grid, losses):
    if tuple(m.classifier.C for m in grid) != prior.C_VALUES or len(losses) != 3 or not np.isfinite(losses).all():
        raise ValueError("Unexpected regularization grid or nonfinite tuning score")
    return next(m for m, loss in zip(grid, losses, strict=True) if loss <= min(losses) + 1e-8)


def tune_arm(split, grid, rows, stocks):
    prior.validate_source(split, rows, "tune", stocks)
    x = fixture_matrix(rows)
    y = np.array([row.label for row in rows])
    weights = mass(rows)
    losses = [float(np.dot(weights, (m.probabilities(x) - y) ** 2)) for m in grid]
    return select_candidate(grid, losses), losses


def calibrate_arm(split, model, rows, stocks):
    prior.validate_source(split, rows, "calibrate", stocks)
    if model.calibration_key_hash:
        raise ValueError("Repeated calibration")
    logits = logit(np.clip(model.probabilities(fixture_matrix(rows)), prior.CLIP, 1 - prior.CLIP))
    y = np.array([row.label for row in rows])
    weight = mass(rows)
    low, high = -40.0, 40.0
    for _ in range(70):
        mid = (low + high) / 2
        if np.dot(weight, expit(logits + mid) - y) > 0:
            high = mid
        else:
            low = mid
    model.offset = (low + high) / 2
    model.calibration_key_hash = prior.digest(sorted(row.key for row in rows))
    error = float(np.dot(weight, expit(logits + model.offset) - y))
    if not abs(error) < 1e-11:
        raise ValueError("Invalid source calibration intercept")
    return error


class TransferGate(AccessGate):
    """Declare an unavailable size sensitivity before requesting the target batch."""

    def seal(self, seals, omitted):
        if omitted is None:
            self.lock_models(seals)
        else:
            if set(seals) != set(ARMS[:2]) or not omitted:
                raise ValueError("Only the size sensitivity can be omitted")
            self.lock_models({**seals, "size_matched": prior.digest(["unavailable", omitted])})
            self.model_digests.pop("size_matched")


def train_sources(gate, producer):
    split = gate.split
    train, dates = gate.source_batch("train", producer)
    pools = {arm: prior.select(train, dates, stocks) for arm, stocks in zip(ARMS[:2], (SOURCES[:1], SOURCES))}
    stocks = {"pekao": SOURCES[:1], "four": SOURCES, "size_matched": SOURCES}
    total = len(pools["pekao"])
    grids = {a: fit_candidates(split, pools[a], stocks[a], prior.C_VALUES, total) for a in ARMS[:2]}
    tune, tune_dates = gate.source_batch("tune", producer)
    models, scores, tune_hashes = {}, {}, {}
    for arm in ARMS[:2]:
        rows = prior.select(tune, tune_dates, stocks[arm])
        models[arm], scores[arm] = tune_arm(split, grids[arm], rows, stocks[arm])
        tune_hashes[arm] = prior.digest(sorted(r.key for r in rows))
    omitted = None
    quota_hash = None
    try:
        sample = prior.equal_size(train, dates)
        if len({r.label for r in sample}) < 2:
            raise ValueError("One-class size sensitivity")
    except ValueError as error:
        omitted = str(error)
    else:
        quota_hash = check_quota(pools["pekao"], sample)
        pools["size_matched"] = sample
        models["size_matched"] = fit_candidates(split, sample, SOURCES, (models["four"].classifier.C,), total)[0]
    cal, cal_dates = gate.source_batch("calibrate", producer)
    errors = {}
    for arm, model in models.items():
        rows = prior.select(cal, cal_dates, stocks[arm])
        errors[arm] = calibrate_arm(split, model, rows, stocks[arm])
    seals = {arm: model.lock_digest() for arm, model in models.items()}
    receipt = {
        "shared_dates": [len(dates), len(tune_dates), len(cal_dates)],
        "source_dates_hash": prior.digest((dates, tune_dates, cal_dates)),
        "fit_rows": {a: len(rows) for a, rows in pools.items()},
        "solver_mass": {a: float(mass(rows, total).sum()) for a, rows in pools.items()},
        "tune_keys": tune_hashes, "tune_losses": scores, "sensitivity_unavailable": omitted,
        "matched_reference_quota_hash": quota_hash,
        "models": seals, "C": {a: model.classifier.C for a, model in models.items()},
        "offsets": {a: model.offset for a, model in models.items()}, "offset_residual": errors,
        "train_keys": {a: m.train_key_hash for a, m in models.items()},
        "calibration_keys": {a: m.calibration_key_hash for a, m in models.items()},
        "schema": [*COUNT_FIELDS[1:], "is_ask"], "fits": 6 + int(omitted is None),
    }
    gate.seal(seals, omitted)
    return models, receipt


@dataclass(frozen=True)
class TargetDesign:
    held_days: tuple
    minimum_dates: tuple
    minimum_rows: int = MIN_ROWS

    def roster(self, role):
        if role != "holdout":
            raise ValueError("Target scoring only")
        split = Split()
        if self.held_days != split.roles["holdout"]:
            raise ValueError("Altered target calendar")
        return tuple(Key(*key) for day in self.held_days for key in split.grid(TARGET, day, role))


def paired_target(split, probabilities, labels, expected_keys, *, unavailable=None):
    expected = set(ARMS) if unavailable is None else set(ARMS[:2])
    if set(probabilities) != expected or not labels:
        raise ValueError("Unexpected transfer arm inventory or empty labels")
    design = TargetDesign(split.roles["holdout"], (44, 18, 18, 54))
    roster = design.roster("holdout")
    known = set(labels)
    if known != expected_keys or not known <= set(roster) or any(type(y) is not int or y not in (0, 1) for y in labels.values()):
        raise ValueError("Foreign target key or non-binary outcome")
    outcomes = tuple(Outcome(key, labels.get(key), unknown_reason=None if key in known else "fixture_unavailable")
                     for key in roster)
    streams = {}
    for arm, by_key in probabilities.items():
        if by_key.keys() != known or any(not 0 <= p <= 1 for p in by_key.values()):
            raise ValueError("Unpaired transfer forecasts")
        stream = Stream("transfer_" + arm, "clean", "calibrated")
        streams[arm] = tuple(Forecast(k, stream, by_key.get(k), None if k in known else "fixture_unavailable")
                             for k in roster)
    formal = score_pair(design, outcomes, streams["pekao"], streams["four"], confidence=.9875)
    slots = formal["gains_by_fixed_slot"]
    intervals = formal["interval"]["slot_intervals"]
    for name, length in (("five_slot", 5), ("ten_slot_sensitivity", 10)):
        actual = intervals[name]
        if (actual["confidence"], actual["draws"], actual["seed"], actual["block_length"]) != (.9875, 20_000, 91703, length):
            raise ValueError("Unregistered transfer interval")
    gains = [x for x in slots if x is not None]
    if len(gains) != len(formal["daily"]) or not np.isclose(np.mean(gains), formal["equal_date_brier_gain"], atol=1e-14, rtol=0):
        raise ValueError("Inconsistent date aggregation")
    descriptive = {}
    if unavailable is None:
        for left, right in (("pekao", "size_matched"), ("size_matched", "four")):
            pair = score_pair(design, outcomes, streams[left], streams[right])
            descriptive[left + "_minus_" + right] = pair["equal_date_brier_gain"]
    return formal, descriptive


def diagnostics(rows, labels, probabilities):
    """Only consume the common joined outcomes after the forecast lock."""
    if set(labels) != {row.key for row in rows}:
        raise ValueError("Diagnostic roster mismatch")
    weights = prior.row_weights(rows)
    y = np.asarray([labels[row.key] for row in rows])
    result = {}
    for arm, forecast in probabilities.items():
        if len(forecast) != len(rows) or not np.isfinite(forecast).all() or not np.all((0 <= forecast) & (forecast <= 1)):
            raise ValueError("Invalid diagnostic probabilities")
        bins = np.minimum((forecast * 10).astype(int), 9)
        reliability = []
        for index in range(10):
            included = bins == index
            def summary(values):
                return float(np.average(values[included], weights=weights[included])) if included.any() else None
            reliability.append({"bin": index, "rows": int(included.sum()), "mean_probability": summary(forecast),
                                "observed_fraction": summary(y)})
        result[arm] = {"brier": float(np.average((forecast - y) ** 2, weights=weights)), "bins": reliability}
    return result


def run(producer=None, labeler=prior.target_truth):
    pin = check_plan()
    split = Split()
    gate = TransferGate(split)
    if producer is None:
        producer = lambda role: prior.fixture_rows(split, role)
    models, receipt = train_sources(gate, producer)
    target, days = gate.target_batch(producer)
    rows = prior.select(target, days, (TARGET,))
    x = fixture_matrix(rows)
    keys = [row.key for row in rows]
    predictions, raw, adjusted = {}, {}, {}
    for arm, m in models.items():
        raw[arm] = m.probabilities(x)
        adjusted[arm] = expit(logit(np.clip(raw[arm], prior.CLIP, 1 - prior.CLIP)) + m.offset)
        predictions[arm] = dict(zip(keys, map(float, adjusted[arm]), strict=True))
    if receipt["models"] != {arm: model.lock_digest() for arm, model in models.items()}:
        raise ValueError("Frozen transfer artifact changed")
    gate.lock_predictions(predictions)
    receipt["mask_hash"] = prior.digest(sorted(keys))
    receipt["feature_hash"] = sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()
    receipt["prefix_hash"] = prior.digest([(row.key, row.last_event_ns) for row in rows])
    receipt["prediction_hash"] = prior.digest([(k, [predictions[a][k] for a in sorted(models)]) for k in sorted(keys)])
    receipt["raw_prediction_hash"] = prior.digest([(key, [float(raw[a][i]) for a in sorted(models)])
                                                   for i, key in enumerate(keys)])
    labels = gate.target_labels(lambda: labeler(rows))
    if set(labels) != gate.score_keys:
        raise ValueError("Target join changed frozen keys")
    formal, descriptive = paired_target(split, predictions, labels, gate.score_keys, unavailable=receipt["sensitivity_unavailable"])
    raw_metrics = diagnostics(rows, labels, raw)
    calibrated_metrics = diagnostics(rows, labels, adjusted)
    for arm, side in zip(ARMS[:2], ("reference", "candidate")):
        if abs(calibrated_metrics[arm]["brier"] - formal["equal_date_scores"][side]["brier"]) > 1e-13:
            raise ValueError("Independent weighted Brier check failed")
    dependencies = ["10D/transfer_split.py", "10D/demo_transfer.py", "12A/scoring.py", "12A/ladder.py",
                    "10A/paired_eval.py", "13D/check_protocol.py", "13D/protocol-v0.2.md", "14D/transfer.py"]
    hashes = {f: sha256((ROOT / "research" / f).read_bytes()).hexdigest() for f in dependencies}
    return {"synthetic_only": True, "access": False, "plan_sha256": pin, "dependency_sha256": hashes, "fit": receipt,
            "method_reference": "Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1, "
                                "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Fictional projection and scoring only.",
            "formal": formal, "descriptive": descriptive, "raw": raw_metrics, "calibrated": calibrated_metrics}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if any(lib["num_threads"] != 1 for lib in threadpool_info()):
            raise RuntimeError("Single-thread numerical libraries required")
        print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))

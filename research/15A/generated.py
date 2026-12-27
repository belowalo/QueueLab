"""Generated-only projection of the 13A calibrated pair and 13D formal streams.

Method credit Adam Marszałek (2023), WSELOB-2017 V1, CC BY 4.0
https://doi.org/10.17632/3g4mhdp899.1 https://creativecommons.org/licenses/by/4.0/
All vectors, dates, probabilities and endpoints are generated.
"""
from pathlib import Path
from math import fsum
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "private/runs/15A"
sys.path.insert(0, str(ROOT / "research/13A"))
import stages
from runtime import (Features, Key, Outcome, STEP_NS, fit_reference_pair, gate, check_pools, peak_bytes)
from draft_models import Fold, fit_intercept, make_predictions, date_weights
from scoring import interval_receipt
sys.path.insert(0, str(ROOT / "research/13D"))
import check_protocol as protocol
import numpy as np
from scipy.special import expit

gate.BASE = BASE
require = gate.require
GROUPS = ("primary", "transfer")
CONTRASTS = protocol.CONTRASTS
SEEDS = protocol.SEEDS
N = 1200
LIMIT = 1080
PLAN = protocol.validate(protocol.read(protocol.PLAN))
require(PLAN == "a5ffc970655e085ef96fe5224b8bc1a2c6755e44760f5ed9567b06f402252a9d", "Unexpected draft")
ARMS = {
    "primary": (("count", None), ("order_aware", None), ("train_prevalence", None),
                ("count_delay_100ms", None),
                *((model, seed) for seed in SEEDS for model in ("scratch_5pct", "masked_5pct"))),
    "transfer": (("transfer_pekao", None), ("transfer_four", None)),
}
protocol.check_groups(dict(zip(("PEKAO", "PKOBP"), ARMS.values(), strict=True)))
METHOD = {"scope": "fictional-only", "reference": "Adam Marszałek (2023), WSELOB-2017 V1",
          "doi": "https://doi.org/10.17632/3g4mhdp899.1", "license": "https://creativecommons.org/licenses/by/4.0/",
          "changes": "Generated vectors, logistic fits, synthetic companion streams, grouped Brier losses."}


def code_pins():
    names = (*stages.CODE, "research/13D/check_protocol.py", "research/13D/protocol-v0.2.json",
             "research/15A/generated.py", "research/15A/shards.py", "research/15A/run.py")
    return {name: gate.digest((ROOT / name).read_bytes()) for name in names}


def roster(split, group, slot):
    instrument = gate.SOURCES[0] if group == "primary" else gate.TARGET
    day = split.roles["holdout"][slot]
    begin, end = split.bounds[day]
    require(end - begin == 600 * STEP_NS, "Changed session duration")
    return [Key(instrument, day, begin + i // 2 * STEP_NS, ("ask", "bid")[i % 2]) for i in range(N)]


def matrix(rng, n):
    x = rng.normal(size=(n, 114))
    x[:, 0] = np.arange(n) % 2 == 0
    x[::10, -1] = np.nan
    return x


def expand(keys, values):
    return [Features(k, tuple(row[:44]), tuple(row[44:])) for k, row in zip(keys, values, strict=True)]


def fit():
    split = gate.Split()
    rng = np.random.default_rng(13001)
    symbol = gate.SOURCES[0]
    blocks, records, lineage = [], [], {}
    for role in gate.SOURCE_ROLES:
        outcomes = []
        for day in split.family_slots(1, symbol, role):
            lower = split.bounds[day][0]
            x = matrix(rng, N)
            keys = [Key(symbol, day, lower + i // 2 * STEP_NS, ("ask", "bid")[i % 2]) for i in range(N)]
            records.extend(expand(keys, x))
            outcomes.extend(Outcome(k, int(r[1] + r[45] + rng.normal() > 1))
                            for k, r in zip(keys, x, strict=True))
        lineage[role] = {"n": len(outcomes), "keys": gate.digest(gate.encode([o.key for o in outcomes])),
                         "labels": gate.digest(gate.encode([o.depth_loss for o in outcomes])),
                         "features": gate.digest(np.asarray([r.count + r.extras for r in records[-len(outcomes):]],
                                                           dtype="<f8").tobytes())}
        blocks.append(Fold(role, tuple(outcomes)))
    pair = fit_reference_pair(*blocks, records)
    keys = [o.key for o in blocks[0].outcomes]
    weights = date_weights(keys)
    prevalence = fsum(w * o.depth_loss for w, o in zip(weights, blocks[0].outcomes, strict=True)) / fsum(weights)
    calibration = blocks[-1]
    cal_keys = [o.key for o in calibration.outcomes]
    offset = fit_intercept(calibration, make_predictions(cal_keys, [prevalence] * len(cal_keys)))
    exported = {}
    for arm, pipeline, cal in zip(stages.ARMS, pair.models, pair.calibrators, strict=True):
        imputer, scaler, clf = [step for _, step in pipeline.steps]
        exported[arm] = {"median": imputer.statistics_.tolist(), "mean": scaler.mean_.tolist(),
                         "scale": scaler.scale_.tolist(), "coef": clf.coef_[0].tolist(),
                         "bias": float(clf.intercept_[0]), "offset": cal.intercept}
    return {"method": METHOD, "design": PLAN, "code": code_pins(), "lineage": lineage,
            "shared_c": pair.selected_c, "pair": exported, "train_rate": prevalence,
            "prevalence_offset": offset.intercept, "calibrated_rate": float(offset.transform([prevalence])[0]),
            "generator": 13001, "seed_pairs": SEEDS, "numeric_pools": check_pools()}


def mask(slot, i):
    if slot == 12:
        return "session_missing"
    if slot == 25 and i >= 1079:
        return "reset"
    if slot == 38 and i >= 1080:
        return "gap"
    return "reset" if i < (slot * 7) % 19 else None


def generated_forecasts(group, slot, keys, params):
    rng = np.random.default_rng([1502, slot, GROUPS.index(group)])
    x = matrix(rng, N)
    prefix = gate.digest(x.astype("<f8").tobytes())
    if group == "primary":
        clean = stages.frozen_values(expand(keys, x), params["pair"])
        delayed = x.copy()
        delayed[:, 1] -= .15
        delay = stages.frozen_values(expand(keys, delayed), params["pair"])["count"]
        prefix = gate.digest(gate.encode([prefix, gate.digest(delayed.astype("<f8").tobytes())]))
        arms = [clean["count"], clean["order-aware"], np.full(N, params["calibrated_rate"]), delay]
        for seed in SEEDS:
            noise = np.random.default_rng([seed, slot]).normal(size=N)
            arms.extend([expit(x[:, 1] + noise - 1.), expit(x[:, 1] + .8 * noise - 1.)])
    else:
        arms = [expit(x[:, 1] - 1.), expit(.8 * x[:, 1] + .2 * x[:, 4] - .9)]
    result = []
    for i, (key, values) in enumerate(zip(keys, np.column_stack(arms).tolist(), strict=True)):
        reason = mask(slot, i)
        delay_reason = "delay_gap" if group == "primary" and i % 151 == 57 and not reason else None
        if reason:
            values = [None] * len(arms)
        if delay_reason:
            values[3] = None
        result.append([key, key.t_ns - 1, reason, delay_reason, values])
    return prefix, result


def generated_labels(group, slot, keys):
    # Independent generated binary outcomes, deliberately including a one-class day.
    rng = np.random.default_rng([1503, slot, GROUPS.index(group)])
    return [[key, None if mask(slot, i) else int(slot != 3 and rng.random() < .28)]
            for i, key in enumerate(keys)]


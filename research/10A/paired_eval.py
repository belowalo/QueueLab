"""Paired scoring for WSELOB-2017 V1 derived forecasts.

Adam Marszałek (2023), DOI 10.17632/3g4mhdp899.1, CC BY 4.0.
Changes are common-key alignment, eligibility, paired losses and score summaries.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, fsum, isfinite, log, log1p
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np


class Key(NamedTuple):
    instrument: str
    session: str
    t_ns: int
    side: str


@dataclass(frozen=True)
class Outcome:
    key: Key
    depth_loss: int | None
    better_quote: bool | None = None
    unknown_reason: str | None = None


@dataclass(frozen=True)
class Prediction:
    key: Key
    probability: float | None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class Pair:
    key: Key
    y: int
    better_quote: bool | None
    reference: float
    candidate: float


@dataclass(frozen=True)
class Pairing:
    rows: tuple[Pair, ...]
    coverage: dict


def index(rows, name):
    result = {}
    for row in rows:
        key = row.key
        if (
            not isinstance(key, Key) or not isinstance(key.instrument, str) or not key.instrument
            or not isinstance(key.session, str) or not key.session
            or isinstance(key.t_ns, bool) or not isinstance(key.t_ns, Integral)
            or key.side not in ("ask", "bid")
        ):
            raise ValueError(f"{name}: invalid observation key {key}")
        if key in result:
            raise ValueError(f"{name}: duplicate observation key {key}")
        result[key] = row
    return result


def validate_prediction(row):
    value = row.probability
    if value is None:
        if not row.unavailable_reason:
            raise ValueError("Unavailable prediction needs a reason")
    elif row.unavailable_reason or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid probability or inconsistent availability")


def validate_outcome(row):
    if row.depth_loss is None:
        if not row.unknown_reason:
            raise ValueError("Unknown outcome needs a reason")
    elif not isinstance(row.depth_loss, Integral) or row.depth_loss not in (0, 1) or row.unknown_reason:
        raise ValueError("Invalid binary outcome or inconsistent eligibility")
    if row.better_quote is not None and not isinstance(row.better_quote, bool):
        raise ValueError("Better-quote flag must be boolean or unknown")


def pair_predictions(outcomes, reference, candidate, *, minimum_per_date=1, require_known_predictions=False):
    """Require exhaustive common scheduled keys, including explicit unknowns."""
    if type(minimum_per_date) is not int or minimum_per_date < 1:
        raise ValueError("Date floor must be a positive integer")
    observed = index(outcomes, "outcomes")
    left = index(reference, "reference")
    right = index(candidate, "candidate")
    if not observed or observed.keys() != left.keys() or observed.keys() != right.keys():
        raise ValueError("Unpaired scheduled keys")
    if len({key.instrument for key in observed}) != 1:
        raise ValueError("Score each instrument separately")
    groups = defaultdict(list)
    coverage = defaultdict(lambda: {
        "scheduled": 0, "known": 0, "paired": 0, "positive": 0,
        "censored_reasons": Counter(), "reference_unavailable_reasons": Counter(),
        "candidate_unavailable_reasons": Counter(),
    })
    for key in sorted(observed):
        y, a, b = observed[key], left[key], right[key]
        validate_outcome(y)
        validate_prediction(a)
        validate_prediction(b)
        stats = coverage[key.session]
        stats["scheduled"] += 1
        if y.depth_loss is None:
            stats["censored_reasons"][y.unknown_reason] += 1
        else:
            stats["known"] += 1
            stats["positive"] += int(y.depth_loss)
            if require_known_predictions and (a.probability is None or b.probability is None):
                raise ValueError(f"Missing prediction on known outcome {key}")
        if a.probability is None:
            stats["reference_unavailable_reasons"][a.unavailable_reason] += 1
        if b.probability is None:
            stats["candidate_unavailable_reasons"][b.unavailable_reason] += 1
        if y.depth_loss is not None and a.probability is not None and b.probability is not None:
            groups[key.session].append(Pair(key, int(y.depth_loss), y.better_quote,
                                           float(a.probability), float(b.probability)))
    rows = []
    for session, stats in coverage.items():
        entries = groups[session]
        n = len(entries)
        stats.update(paired=n, paired_positive=sum(row.y for row in entries),
                     paired_fraction=n / stats["scheduled"], usable=n >= minimum_per_date)
        if stats["usable"]:
            rows.extend(entries)
    return Pairing(tuple(rows), dict(coverage))


def average_precision(y, p):
    """Threshold-wise AP with tied probabilities handled as a group."""
    positives = sum(y)
    if positives == 0 or positives == len(y):
        return None
    groups = defaultdict(list)
    for target, probability in zip(y, p, strict=True):
        groups[probability].append(target)
    seen = true_positives = 0
    terms = []
    for probability in sorted(groups, reverse=True):
        here = groups[probability]
        seen += len(here)
        added = sum(here)
        true_positives += added
        terms.append(added / positives * true_positives / seen)
    return fsum(terms)


def scores(y, p):
    n = len(y)
    if n == 0 or n != len(p):
        raise ValueError("Need an aligned nonempty sample")
    bins = defaultdict(list)
    for target, probability in zip(y, p, strict=True):
        if target not in (0, 1) or not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Expected binary targets and valid probabilities")
        bins[min(int(probability * 10), 9)].append((target, probability))
    positive = sum(y)
    mean = fsum(p) / n
    return {
        "n": n, "positive": positive, "prevalence": positive / n,
        "mean_probability": mean, "calibration_gap": mean - positive / n,
        "brier": fsum((target - probability) ** 2 for target, probability in zip(y, p, strict=True)) / n,
        "log_loss": fsum(
            -log(min(1 - 1e-15, max(1e-15, prob))) if target else
            -log1p(-min(1 - 1e-15, max(1e-15, prob)))
            for target, prob in zip(y, p, strict=True)
        ) / n,
        "average_precision": average_precision(y, p),
        "bands": [
            {"band": i, "lower": i / 10, "n": len(values),
             "mean_probability": fsum(prob for _, prob in values) / len(values),
             "frequency": sum(target for target, _ in values) / len(values)}
            for i, values in sorted(bins.items())
        ],
    }


def paired_report(pairing):
    by_date = defaultdict(list)
    for row in pairing.rows:
        by_date[row.key.session].append(row)
    daily = {}
    for session, rows in sorted(by_date.items()):
        y = [r.y for r in rows]
        a = scores(y, [r.reference for r in rows])
        b = scores(y, [r.candidate for r in rows])
        daily[session] = {"reference": a, "candidate": b, "brier_gain": a["brier"] - b["brier"]}
    gain = {day: value["brier_gain"] for day, value in daily.items()}
    count = len(gain)
    return {
        "coverage": pairing.coverage, "daily": daily,
        "equal_date_brier_gain": fsum(gain.values()) / count if count else None,
        "leave_one_date_out": {day: fsum(x for k, x in gain.items() if k != day) / (count - 1)
                               for day in gain} if count > 1 else {},
        "equal_date_scores": {
            side: {
                field: fsum(row[side][field] for row in daily.values() if row[side][field] is not None)
                / sum(row[side][field] is not None for row in daily.values())
                if any(row[side][field] is not None for row in daily.values()) else None
                for field in ("brier", "log_loss", "average_precision", "prevalence", "calibration_gap")
            } for side in ("reference", "candidate")
        },
    }


def risk_coverage(pairing, coverages=(.25, .5, .75, 1.), *, anchor="candidate"):
    """Keep common keys ranked by a fixed arm's confidence, within each date."""
    if anchor not in ("reference", "candidate"):
        raise ValueError("Risk-coverage anchor must be one of the paired arms")
    coverages = tuple(coverages)
    if any(not 0 < requested <= 1 for requested in coverages):
        raise ValueError("Requested coverage must be in (0, 1]")
    by_date = defaultdict(list)
    for row in pairing.rows:
        by_date[row.key.session].append(row)
    coverage_rows = []
    def confidence(row):
        p = getattr(row, anchor)
        return max(p, 1 - p)

    for day, rows in sorted(by_date.items()):
        ordered = sorted(rows, key=confidence, reverse=True)
        conf = [confidence(row) for row in ordered]
        for requested in coverages:
            limit = conf[ceil(requested * len(ordered)) - 1]
            selected = [row for row, c in zip(ordered, conf, strict=True) if c >= limit]
            n = len(selected)
            entry = {"session": day, "requested": requested, "actual": n / len(rows), "n": n,
                     "positive": sum(r.y for r in selected), "anchor": anchor, "confidence_cutoff": limit}
            for arm in ("reference", "candidate"):
                entry[arm + "_brier"] = fsum((r.y - getattr(r, arm)) ** 2 for r in selected) / n
                entry[arm + "_error_rate"] = sum(r.y != (getattr(r, arm) >= .5) for r in selected) / n
            coverage_rows.append(entry)
    return coverage_rows


def matched_quote_errors(pairing, threshold=.5):
    if not 0 < threshold < 1:
        raise ValueError("Need an interior classification threshold")
    groups = defaultdict(list)
    for row in pairing.rows:
        label = "unknown" if row.better_quote is None else "improved" if row.better_quote else "not_improved"
        groups[row.key.session, label].append(row)
    summaries = []
    for (day, label), rows in sorted(groups.items()):
        n = len(rows)
        summary = {"session": day, "quote_group": label, "n": n, "positive": sum(r.y for r in rows)}
        for arm in ("reference", "candidate"):
            summary[arm + "_brier"] = fsum((r.y - getattr(r, arm)) ** 2 for r in rows) / n
            for field, y in (("false_positive", 0), ("true_positive", 1)):
                summary[f"{arm}_{field}"] = sum(r.y == y and getattr(r, arm) >= threshold for r in rows)
            summary[arm + "_false_negative"] = summary["positive"] - summary[arm + "_true_positive"]
        summary["brier_gain"] = summary["reference_brier"] - summary["candidate_brier"]
        summaries.append(summary)
    return summaries


def circular_slot_interval(slot_gains, *, block_length=5, draws=20_000, seed=91703, confidence=.95):
    """Resample fixed circular slot blocks, retaining missing slots."""
    entries = list(slot_gains)
    n = len(entries)
    if not entries or block_length < 1 or n % block_length or draws < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid circular bootstrap geometry")
    values = np.array([np.nan if entry is None else entry for entry in entries], dtype=float)
    if any(entry is not None and not isfinite(entry) for entry in entries) or np.isnan(values).all():
        raise ValueError("Need finite paired values on at least one slot")
    rng = np.random.default_rng(seed)
    output = []
    remaining = draws
    redrawn = 0
    offsets = np.arange(block_length)
    while remaining:
        size = min(remaining, 2048)
        starts = rng.integers(n, size=(size, n // block_length))
        sampled = values[((starts[..., None] + offsets) % n).reshape(size, n)]
        counts = np.isfinite(sampled).sum(axis=1)
        good = counts > 0
        output.extend(np.nansum(sampled[good], axis=1) / counts[good])
        remaining -= int(good.sum())
        redrawn += int((~good).sum())
    alpha = round((1 - confidence) / 2, 15)
    lower, upper = np.quantile(output, [alpha, 1 - alpha], method="linear")
    return {"lower": float(lower), "upper": float(upper), "draws": draws, "redrawn": redrawn,
            "scheduled_slots": n, "usable_slots": int(np.isfinite(values).sum()),
            "block_length": block_length, "seed": seed, "confidence": confidence}

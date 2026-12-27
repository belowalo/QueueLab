"""Offline Study 4 integration. Only the fictional 12A calendar is accepted."""
from collections import defaultdict
from dataclasses import dataclass
import json
from math import fsum
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[2]
for folder in ("12A", "13D"):
    sys.path.insert(0, str(ROOT / "research" / folder))

from fixtures import fixture_design, partitions
from ladder import Forecast, Stream
from scoring import as_predictions, interval_receipt
from paired_eval import index, pair_predictions
from check_protocol import SEEDS, paired_seed_delta

ARMS = ("scratch_5pct", "masked_5pct")


@dataclass(frozen=True)
class Arm:
    seed: int
    stream: Stream
    subset_digest: str
    rows: tuple[Forecast, ...]


def score(design, outcomes, arms):
    if design != fixture_design(design.starts):
        raise ValueError("Only 12A fictional calendars")
    observed = index(outcomes, "outcomes")
    if observed.keys() != set(design.roster("holdout")):
        raise ValueError("Missing or unexpected outcome keys")
    roster = {}
    for arm in arms:
        identity = arm.seed, arm.stream.model
        if type(arm.seed) is not int or identity in roster or arm.stream != Stream(arm.stream.model, "clean", "raw"):
            raise ValueError("Invalid or duplicate stream")
        stream, preds = as_predictions(arm.rows)
        if stream != arm.stream or any(type(p.probability) is bool for p in preds):
            raise ValueError("Stream mismatch or boolean forecast")
        roster[identity] = arm.subset_digest, preds
    if roster.keys() != {(seed, model) for seed in SEEDS for model in ARMS}:
        raise ValueError("Incomplete formal seed roster")

    daily = defaultdict(dict)
    coverage = None
    for seed in SEEDS:
        (a, left), (b, right) = [roster[seed, model] for model in ARMS]
        if not a or a != b:
            raise ValueError("Unpaired label subset")
        pair = pair_predictions(observed.values(), left, right, minimum_per_date=design.minimum_rows,
                                require_known_predictions=True)
        if coverage is None:
            coverage = pair.coverage
        if coverage != pair.coverage:
            raise ValueError("Inconsistent seed coverage or reasons")
        for row in pair.rows:
            ref, cand = daily[row.key.session].setdefault(seed, ({}, {}))
            ref[row.key] = (row.y-row.reference)**2
            cand[row.key] = (row.y-row.candidate)**2

    days = design.held_days
    if len(daily) < design.minimum_dates[-1]:
        raise ValueError("Usable date floor failed")
    gains = {day: paired_seed_delta(daily[day]) for day in days if day in daily}
    slots = [gains.get(day) for day in days]
    return dict(generated_only=True, seeds=SEEDS, coverage=coverage, days=days,
                gain_by_slot=slots, mean_gain=fsum(gains.values())/len(gains),
                omit={day:fsum(v for d,v in gains.items() if d!=day)/(len(gains)-1) for day in gains},
                receipt=interval_receipt(slots, level=.9875))


def generated():
    design = fixture_design(12)
    outcomes = partitions(design)["holdout"].outcomes
    arms = []
    for seed in SEEDS:
        for model in ARMS:
            stream = Stream(model, "clean", "raw")
            rows = []
            for i, key in enumerate(design.roster("holdout")):
                p = .2 + ((i*seed) % 19)/100 + (.04 if model == ARMS[1] else 0)
                rows.append(Forecast(key, stream, p))
            arms.append(Arm(seed, stream, f"fixture-subset-{seed}", tuple(rows)))
    return design, outcomes, arms


if __name__ == "__main__":
    result = score(*generated())
    path = ROOT / "private/runs/14C/fixture.json"
    content = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Repeat mismatch")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(result["mean_gain"], result["receipt"])

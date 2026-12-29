"""Paired Brier comparisons on a fixed chronological roster."""
import math
import random
from collections import defaultdict


def daily(roster, labels, left, right, minimum=1):
    """Mappings keyed by (session, time, side). Labels define the schedule."""
    if not roster or len(set(roster)) != len(roster) or type(minimum) is not int or minimum < 1:
        raise ValueError("Invalid roster or coverage floor")
    if (left.keys() | right.keys()) - labels.keys():
        raise ValueError("Unscheduled forecast")
    groups = defaultdict(list)
    sessions = set(roster)
    for key in sorted(labels):
        session, _, _ = key
        if session not in sessions:
            raise ValueError("Unknown session")
        y, p, q = labels[key], left.get(key), right.get(key)
        if y not in (None, 0, 1):
            raise ValueError("Invalid outcome")
        for value in (p, q):
            if value is not None and not 0 <= value <= 1:
                raise ValueError("Invalid forecast")
        if None not in (y, p, q):
            groups[session].append((p-y)**2 - (q-y)**2)
    counts = [len(groups[s]) for s in roster]
    losses = [math.fsum(groups[s])/n if n >= minimum else None
              for s, n in zip(roster, counts)]
    return counts, losses


def percentile(ordered, fraction):
    rank = fraction * (len(ordered)-1)
    index = int(rank)
    return ordered[index] + (rank-index)*(ordered[math.ceil(rank)]-ordered[index])


def interval(slots, block=5, draws=20000, seed=91703, alpha=0.05):
    """Circular blocks, including missing slots. Return mean, bounds and redraws."""
    n = len(slots)
    if not 0 < block <= n or n % block or draws < 1 or not 0 < alpha < 1:
        raise ValueError("Check block, draws and alpha")
    valid = [x for x in slots if x is not None]
    if not valid or not all(map(math.isfinite, valid)):
        raise ValueError("No usable sample or nonfinite value")
    rng = random.Random(seed)
    blocks = [[slots[(i+j)%n] for j in range(block) if slots[(i+j)%n] is not None]
              for i in range(n)]
    values = []
    empty = 0
    while len(values) < draws:
        sample = []
        for _ in range(n//block):
            sample.extend(rng.choice(blocks))
        if sample:
            values.append(math.fsum(sample)/len(sample))
        else:
            empty += 1
    values.sort()
    return (math.fsum(valid)/len(valid), percentile(values, alpha/2),
            percentile(values, 1-alpha/2), empty)


if __name__ == "__main__":
    dates = list(range(60))
    truth, baseline, candidate = {}, {}, {}
    for day in dates:
        for tick in range(8):
            for side in ("ask","bid"):
                key = day, tick, side
                truth[key] = int((day+tick)%4 == 0)
                baseline[key] = 0.25
                if day not in (7,28,45):
                    candidate[key] = 0.2 + 0.05*((day+tick)%3)
    coverage, slots = daily(dates, truth, baseline, candidate, minimum=15)
    print("Fictional sessions with paired coverage", sum(x is not None for x in slots))
    print("Mean gain, descriptive 95% bounds, redraws", interval(slots))

"""One artificial bid queue per independent episode. Times in seconds."""
from random import Random
from statistics import mean


def snapshot(events, cutoff):
    orders = {}
    for time, price, key, size in sorted(events, key=lambda event: event[0]):
        if time >= cutoff:
            break
        level = orders.setdefault(price, {})
        if size:
            level[key] = size
        else:
            level.pop(key, None)
    return {p: list(level.values()) for p, level in orders.items() if level}


def observe(events, lag=0):
    start = snapshot(events, 30)
    price = max(start)
    sizes = start[price]
    visible = snapshot(events, 30 - lag)
    queue = visible[max(visible)]
    remaining = sum(snapshot(events, 60).get(price, []))
    return max(queue) / sum(queue), int(2 * remaining <= sum(sizes))


def episodes(seed=42):
    """Each minute starts with fresh IDs and no preceding state."""
    rng = Random(seed)
    for minute in range(400):
        events = [(0, 100, 0, 50), (1, 100, 1, 50)]
        if rng.random() < .5:
            events.extend([(29.95, 100, 0, 80), (29.95, 100, 1, 20)])
        events.append((30, 101, 2, 10))
        if rng.random() < .6:
            events.append((45, 100, rng.randrange(2), 0))
        yield minute, events


def fit(history):
    """Laplace-smoothed empirical risk by largest-order share."""
    groups = {}
    for share, loss in history:
        labels = groups.setdefault(share, [])
        labels.append(loss)
    return {key: (1 + sum(labels)) / (2 + len(labels)) for key, labels in groups.items()}


def paired(events, model, baseline):
    share, outcome = observe(events)
    stale, same = observe(events, .1)
    if outcome != same:
        raise ValueError("shifted label")
    forecasts = (baseline, model.get(share, baseline), model.get(stale, baseline))
    return tuple((p - outcome) ** 2 for p in forecasts)


def run():
    stream = episodes()
    history = [observe(next(stream)[1]) for _ in range(300)]
    model = fit(history)
    baseline = mean(y for _, y in history)
    errors = [paired(events, model, baseline) for _, events in stream]
    naive, clean, delayed = map(mean, zip(*errors))
    gain = mean(a - b for a, b, _ in errors)
    harm = mean(c - b for _, b, c in errors)
    print("FICTIONAL | 300 train | 100 paired evaluation episodes")
    print(f"Brier   prevalence {naive:.6f}   learned {clean:.6f}   delayed {delayed:.6f}")
    print(f"Prevalence minus learned {gain:+.6f}   delayed minus clean {harm:+.6f}")


if __name__ == "__main__":
    run()

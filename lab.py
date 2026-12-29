"""One artificial bid queue per independent episode. Times in seconds."""
from replay import snapshot, observe, episodes, fit
from statistics import mean


def scores():
    stream = episodes()
    train = [observe(next(stream)[1]) for _ in range(240)]
    model = fit(train)
    prior = mean(y for _, y in train)
    calibration = [observe(next(stream)[1]) for _ in range(60)]
    offset = mean(y - model[x] for x, y in calibration)

    def adjust(x):
        return min(1, max(0, model[x] + offset))

    rows = []
    for minute, tape in stream:
        x, y = observe(tape)
        stale, _ = observe(tape, .1)
        rows.append([minute, y, prior, model[x], adjust(x), adjust(stale)])
    return rows


def export():
    import json
    rows = scores()
    metrics = []
    for i in range(2, 6):
        residuals = [row[i] - row[1] for row in rows]
        metrics.append([mean(v*v for v in residuals), mean(residuals)])
    return "const sample = " + json.dumps(dict(rows=rows, metrics=metrics)) + ";\n"


if __name__ == "__main__":
    from pathlib import Path
    import sys
    output = export()
    target = Path(__file__).with_name("sample.js")
    if "--check" in sys.argv:
        if target.read_bytes() != output.encode():
            raise SystemExit("Sample drift")
    else:
        target.write_bytes(output.encode())
    print(output.split('"metrics": ')[1])

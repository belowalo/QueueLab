"""Rescore the two private exports and check paired key and repeat integrity."""
import csv
import json
from collections import defaultdict
from math import fsum, isfinite

from compare import MODELS, OUTPUT, SCORE_KEYS, read_design, read_scratch, pilot


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check():
    cfg = read_design()
    directories = [OUTPUT / name for name in ("grid", "repeat")]
    recovered = [json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                 for folder in directories]
    for folder, report in zip(directories, recovered, strict=True):
        assert pilot.digest(folder / "predictions.csv") == report["predictions_sha256"]
        assert all(pilot.digest(pilot.PANEL / file) == checksum for file, checksum in report["panel_sha256"].items())
    assert recovered[0]["predictions_sha256"] == recovered[1]["predictions_sha256"]
    matches = [entry["by_day"] for entry in recovered[0]["results"]]
    assert matches == [entry["by_day"] for entry in recovered[1]["results"]]

    truth = {}
    for row in csv_rows(pilot.PANEL / "labels.csv"):
        key = row["day"], int(row["t_ns"]), row["side"]
        assert key not in truth
        truth[key] = int(row["depth_loss"])
    expected = {(day, t, side) for day in cfg["eval_days"] for t in pilot.grid(day)[:-1] for side in pilot.SIDES}
    archived, _ = read_scratch()
    reports = {(entry["seed"], entry["label_percent"]): entry for entry in recovered[0]["results"]}
    scores = defaultdict(list)
    observed = defaultdict(set)
    for row in csv_rows(directories[0] / "predictions.csv"):
        assert set(SCORE_KEYS + MODELS) == row.keys() and row["instrument"] == cfg["instrument"]
        setting = int(row["seed"]), int(row["label_percent"])
        key = row["day"], int(row["t_ns"]), row["side"]
        assert key not in observed[setting] and key in expected
        observed[setting].add(key)
        y = truth[key]
        assert y in (0, 1)
        all_p = [float(row[model]) for model in MODELS]
        assert all(isfinite(p) and 0 <= p <= 1 for p in all_p)
        assert tuple(all_p[2:]) == archived[setting][key]
        for model, p in zip(MODELS, all_p, strict=True):
            scores[setting, key[0], model].append((y, p))

    assert observed.keys() == reports.keys() == archived.keys()
    assert all(keys == expected for keys in observed.values())
    for (setting, day, model), rows in scores.items():
        metrics = reports[setting]["by_day"][day]["metrics"][model]
        positives = sum(y for y, _ in rows)
        n = len(rows)
        assert n == metrics["n"] == 1200 and positives == metrics["positives"]
        brier = fsum((p-y)**2 for y, p in rows) / n
        gap = (fsum(p for _, p in rows) - positives) / n
        assert abs(brier-metrics["brier"]) < 1e-14 and abs(gap-metrics["calibration_gap"]) < 1e-14
        if model != "tcn":
            tcn_brier = reports[setting]["by_day"][day]["metrics"]["tcn"]["brier"]
            assert abs(brier-tcn_brier-reports[setting]["by_day"][day]["tcn_gain"][model]) < 1e-14
    print(f"Verified {sum(map(len, observed.values())):,} paired rows, {len(scores)} scores, scratch parity and identical repeats.")


if __name__ == "__main__":
    check()

"""Verify private default-run exports and independently recompute Brier."""

import csv
import json

import numpy as np

from pilot import CONFIG, DAYS, KEY, OUTPUT, PANEL, digest, grid

ARMS = ("scratch", "pretrained", "scratch_equal_supervised", "train_prevalence")


def verify():
    first, repeat = OUTPUT / "pilot", OUTPUT / "repeat"
    a, b = (json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            for folder in (first, repeat))
    assert digest(CONFIG) == a["config_sha256"] == b["config_sha256"]
    assert all(digest(PANEL / name) == checksum for name, checksum in a["panel_sha256"].items())
    assert all(digest(CONFIG.with_name(name)) == checksum for name, checksum in a["code_sha256"].items())
    assert digest(first / "predictions.csv") == a["prediction_sha256"]
    assert digest(repeat / "predictions.csv") == b["prediction_sha256"] == a["prediction_sha256"]

    with (PANEL / "labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = {tuple(row[key] for key in KEY): int(row["depth_loss"]) for row in csv.DictReader(stream)}
    with (first / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all((row["instrument"], row["seed"], row["label_percent"]) == ("PEKAO", "17", "5")
               for row in rows)
    expected = [(day, str(t), side) for day in DAYS[3:] for t in grid(day)[:-1] for side in ("ask", "bid")]
    keys = [tuple(row[col] for col in KEY) for row in rows]
    assert expected == keys
    actual = a["results"][0]
    gains = []
    for day, fold in actual["by_day"].items():
        pairs = [(row, labels[key]) for row, key in zip(rows, keys, strict=True) if key[0] == day]
        scores = {}
        for model in ARMS:
            p = np.array([float(row[model]) for row, _ in pairs])
            y = np.array([label for _, label in pairs])
            assert len(p) == 1200 and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            scores[model] = np.mean((p-y)**2)
            assert len(y) == fold["metrics"][model]["n"] and sum(y) == fold["metrics"][model]["positives"]
            assert abs(scores[model] - fold["metrics"][model]["brier"]) < 1e-14
        gain = scores["scratch"] - scores["pretrained"]
        assert abs(gain - fold["gain"]) < 1e-14
        assert abs(scores["scratch_equal_supervised"] - scores["pretrained"] - fold["equal_supervised_gain"]) < 1e-14
        gains.append(gain)
    assert abs(np.mean(gains)-actual["mean_gain"]) < 1e-14
    print("Verified 3,600 PEKAO held keys, all four scores and matching repeat predictions.")


if __name__ == "__main__":
    verify()

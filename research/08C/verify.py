"""Verify the repeat export and independently rescore paired predictions."""

from pathlib import Path
import json

from ablate import ORIGINAL, PANEL, RUN, digest, paired_gain
import numpy as np
import pandas as pd

first, second = (RUN / name for name in ("results", "repeat"))
for name in ("metrics.json", "predictions.csv"):
    assert digest(first / name) == digest(second / name)
result = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
assert digest(first / "predictions.csv") == result["predictions_sha256"]
assert all(digest(ORIGINAL / name) == checksum for name, checksum in result["original_sha256"].items())
assert all(digest(PANEL / name) == checksum for name, checksum in result["panel_input_sha256"].items())

predictions = pd.read_csv(first / "predictions.csv", dtype={"day": str})
keys = ["day", "t_ns", "side"]
assert len(predictions) == 3600 and not predictions.duplicated(keys).any()
labels = pd.read_csv(PANEL / "labels.csv", dtype={"day": str})
scored = predictions.merge(labels[[*keys, "depth_loss"]], on=keys, validate="one_to_one")
assert len(scored) == len(predictions)
baseline = json.loads((ORIGINAL / "metrics.json").read_text(encoding="utf-8"))
assert baseline["mean_gain"]["aggregate_with_count"] < 0
assert result["mean_gain"]["full_C1"] < 0
for day, fold in result["folds"].items():
    rows = scored.loc[scored.day.eq(day)]
    y = rows.depth_loss.to_numpy()
    assert len(rows) == fold["n"] == 1200 and y.sum() == fold["positives"]
    refs = {"full_C1": ("count", "full"), "C001": ("count_C001", "full_C001"),
            "forest": ("count_forest", "full_forest")}
    for name in ("composition", "unknown_age", "age_values", "placebo_1702",
                 "placebo_1703", "placebo_1704"):
        refs[name] = ("count", name)
    for name, (left, right) in refs.items():
        assert abs(paired_gain(y, rows[left], rows[right]) - fold["contrasts"][name]) < 1e-14
    for name, values in fold["metrics"].items():
        probs = rows[name].to_numpy()
        assert len(probs) == values["n"] and np.isfinite(probs).all()
        assert int(sum(band["n"] for band in values["bands"])) == len(y)
        assert abs(np.mean((y-probs)**2) - values["brier"]) < 1e-14
    for new, old in (("count", "aggregate_with_count"), ("full", "order_aware")):
        old_brier = baseline["dates"][day]["metrics"][old]["brier"]
        assert abs(fold["metrics"][new]["brier"] - old_brier) < 1e-9
print("Verified deterministic exports, original and panel hashes, 3,600 held keys and paired Brier scores.")

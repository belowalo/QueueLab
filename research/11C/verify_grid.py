"""Independently verify the private 11C grid against labels and the 10C run."""
from collections import defaultdict
import csv
import json
import math

from run_grid import OUTPUT, PERCENTS, SEEDS, pilot

ARMS = ("scratch", "pretrained", "scratch_equal_supervised", "train_prevalence")


def tally(observed, predicted):
    if not observed or len(observed) != len(predicted) or any(
        y not in (0, 1) or not 0 <= p <= 1 for y, p in zip(observed, predicted, strict=True)
    ):
        raise ValueError("Expected finite, paired probability and binary-label observations")
    bins = defaultdict(list)
    for y, p in zip(observed, predicted, strict=True):
        bins[min(int(p * 10), 9)].append((y, p))
    n, positives = len(observed), sum(observed)
    return dict(
        n=n, positives=positives,
        brier=math.fsum((p-y)**2 for y,p in zip(observed, predicted, strict=True)) / n,
        calibration_gap=(math.fsum(predicted)-positives) / n,
        bins=[
            dict(lower=k/10, n=len(items), confidence=math.fsum(p for _, p in items)/len(items),
                 rate=sum(y for y, _ in items)/len(items))
            for k, items in sorted(bins.items())
        ],
    )


def check(actual, reported):
    assert actual["n"] == reported["n"] and actual["positives"] == reported["positives"]
    for metric in ("brier", "calibration_gap"):
        assert abs(actual[metric] - reported[metric]) < 1e-14
    for left, right in zip(actual["bins"], reported["bins"], strict=True):
        assert left["n"] == right["n"] and left["lower"] == right["lower"]
        assert all(abs(left[k] - right[k]) < 1e-14 for k in ("confidence", "rate"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    first, repeat = (OUTPUT / name for name in ("grid", "repeat"))
    saved = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    rerun = json.loads((repeat / "metrics.json").read_text(encoding="utf-8"))
    assert pilot.digest(first / "predictions.csv") == saved["prediction_sha256"]
    assert pilot.digest(repeat / "predictions.csv") == rerun["prediction_sha256"] == saved["prediction_sha256"]
    assert all(pilot.digest(pilot.PANEL / name) == sha for name, sha in saved["panel_sha256"].items())
    assert pilot.digest(pilot.CONFIG) == saved["config_sha256"] == rerun["config_sha256"]
    assert all(pilot.digest(pilot.CONFIG.with_name(name)) == sha for name, sha in saved["code_sha256"].items())
    for field in ("seed", "label_percent", "by_day", "mean_gain", "mean_equal_supervised_gain"):
        assert [x[field] for x in saved["results"]] == [x[field] for x in rerun["results"]]

    def key(row):
        return tuple(row[name] for name in pilot.KEY)

    labels = {key(row): int(row["depth_loss"]) for row in read_rows(pilot.PANEL / "labels.csv")}
    expected = [(day, str(t), side) for day in pilot.DAYS[3:]
                for t in pilot.grid(day)[:-1] for side in pilot.SIDES]
    groups = defaultdict(list)
    for row in read_rows(first / "predictions.csv"):
        assert row["instrument"] == "PEKAO"
        groups[(int(row["seed"]), int(row["label_percent"]))].append(row)
    settings = [(seed, fraction) for seed in SEEDS for fraction in PERCENTS]
    assert list(groups) == settings == [(x["seed"], x["label_percent"]) for x in saved["results"]]
    assert groups[(17, 5)] == read_rows(pilot.OUTPUT / "pilot/predictions.csv")
    train_keys = [(day, t, side) for day in pilot.DAYS[:3]
                  for t in pilot.grid(day)[:-1] for side in pilot.SIDES]
    for seed in SEEDS:
        subsets = [set(pilot.label_subset(train_keys, percent, seed)) for percent in PERCENTS]
        assert subsets[0] < subsets[1] < subsets[2]
        assert list(map(len, subsets)) == [180, 900, 3600]
    for setting, report in zip(settings, saved["results"], strict=True):
        seed, percent = setting
        indices = pilot.label_subset(train_keys, percent, seed)
        chosen = [train_keys[index] for index in indices]
        assert report["training"]["labeled_windows"] == len(chosen)
        assert report["training"]["labeled_positives"] == sum(
            labels[(day, str(t), side)] for day, t, side in chosen
        )
        updates = report["training"]["stages"]
        assert [updates[phase]["updates"] for phase in ("scratch", "masked", "fine_tune")] == [256, 128, 128]
        assert report["training"]["eligible_unlabeled_windows"] == 3582
        rows = groups[setting]
        assert [key(row) for row in rows] == expected
        gain, equal = [], []
        assert list(report["by_day"]) == list(pilot.DAYS[3:])
        for day, fold in report["by_day"].items():
            day_rows = [row for row in rows if row["day"] == day]
            y = [labels[key(row)] for row in day_rows]
            score = {}
            for arm in ARMS:
                actual = tally(y, [float(row[arm]) for row in day_rows])
                check(actual, fold["metrics"][arm])
                score[arm] = actual["brier"]
            gain.append(score["scratch"] - score["pretrained"])
            equal.append(score["scratch_equal_supervised"] - score["pretrained"])
            assert abs(gain[-1] - fold["gain"]) < 1e-14
            assert abs(equal[-1] - fold["equal_supervised_gain"]) < 1e-14
        assert abs(math.fsum(gain)/3 - report["mean_gain"]) < 1e-14
        assert abs(math.fsum(equal)/3 - report["mean_equal_supervised_gain"]) < 1e-14
    print("Verified 32,400 predictions, 108 day-arm scores, calibration bins, byte-identical repeat, and exact 10C pilot parity.")


if __name__ == "__main__":
    verify()

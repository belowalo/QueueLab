"""Independently rescore the private WSELOB-2017 sweep by observation key.

Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Changes: verify keyed paired losses and exact scenario aliases against locked labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["day", "t_ns", "side"]


def verify(path):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf8"))
    with (path / "paired_losses.csv").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != metrics["losses_sha256"]:
            raise ValueError("paired output hash mismatch")
    predictions = pd.read_csv(path / "paired_losses.csv", dtype={"day": str}, float_precision="round_trip")
    if predictions.duplicated(["instrument", "model", "scenario", *KEYS]).any():
        raise ValueError("duplicate scenario and observation keys")
    labels = pd.read_csv(ROOT / "private/runs/07C/panel/labels.csv", dtype={"day": str})
    labels = labels[[*KEYS, "depth_loss"]].sample(frac=1, random_state=41)
    reference_keys = pd.MultiIndex.from_frame(labels[labels.day.isin(metrics["folds"])][KEYS]).sort_values()
    cases = set(item["id"] for item in metrics["scenarios"])
    if set(predictions.scenario.unique()) != cases or len(cases) != 13:
        raise ValueError("wrong scenario set")
    raw = {}
    for case, group in predictions.groupby("scenario"):
        ordered = group.set_index(KEYS, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(ordered.index, reference_keys)
        raw[case] = ordered

    for case, reference in metrics["aliases"].items():
        columns = [column for column in raw[case] if column != "scenario"]
        pd.testing.assert_frame_equal(raw[case][columns], raw[reference][columns], check_exact=True)

    for case, group in raw.items():
        merged = group.reset_index().merge(labels, on=KEYS, how="left", validate="one_to_one")
        eligible = merged.depth_loss.notna() & merged.p_clean.notna() & merged.probability.notna()
        if not eligible.equals(merged.clean_loss.notna() & merged.scenario_loss.notna()):
            raise ValueError("paired loss availability disagrees with inputs")
        for day, daily in merged.groupby("day"):
            expected = metrics["paired_by_date"][day][case]
            paired = daily.loc[eligible.loc[daily.index]]
            if len(paired) != expected["paired"]:
                raise ValueError("paired coverage mismatch")
            if paired.empty:
                continue
            clean_loss = (paired.depth_loss - paired.p_clean) ** 2
            case_loss = (paired.depth_loss - paired.probability) ** 2
            np.testing.assert_allclose(clean_loss, paired.clean_loss, rtol=0, atol=1e-15)
            np.testing.assert_allclose(case_loss, paired.scenario_loss, rtol=0, atol=1e-15)
            np.testing.assert_allclose([clean_loss.mean(), case_loss.mean(), (case_loss-clean_loss).mean()],
                                       [expected["clean_brier"], expected["brier"], expected["delay_harm"]],
                                       rtol=0, atol=1e-15)
    print(f"Verified {len(predictions)} rows and {len(metrics['aliases'])} exact aliases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run):
        parser.error("run must be a simple identifier")
    verify(ROOT / "private/runs/11B" / args.run)


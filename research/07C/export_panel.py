"""Export only the frozen six PEKAO sessions through the 07B snapshot API."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from queuelab.warsaw_targets import DAYS, FEATURE_FIELDS, LABEL_FIELDS, SIDES, VIEWS, panel_rows

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "private" / "runs" / "07C"
ORDER_FILE = ROOT / "private" / "runs" / "07" / "PEKAO_lob_2017_zlib.h5"
ORDER_SHA256 = "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6"
ATTRIBUTION = {
    "author": "Adam Marszałek",
    "year": 2023,
    "title": "WSELOB-2017",
    "release": "Mendeley Data V1",
    "doi": "https://doi.org/10.17632/3g4mhdp899.1",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": (
        "Read-only PEKAO order table replay, strict prefix snapshots, "
        "top-five order book features, and fixed-price displayed depth loss "
        "labels. No trade data was joined."
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observe(counts, feature, label):
    counts["scheduled"] += 1
    loss = label["depth_loss"]
    if loss is None:
        counts["unknown"] += 1
        counts["unknown_reasons"][label["unknown_reason"]] += 1
    else:
        counts["known"] += 1
        counts["loss" if loss else "no_loss"] += 1
        counts["better_quote_at_end"] += label["better_quote_at_end"]
        counts["loss_with_better_quote"] += loss * label["better_quote_at_end"]
    own_best = f"{feature['side']}_1"
    counts["start_has_best"] += feature[f"{own_best}_price"] is not None
    counts["start_has_best_and_flow"] += feature[f"{own_best}_net_flow"] is not None


def empty_counts():
    return dict.fromkeys((
        "scheduled", "known", "loss", "no_loss", "unknown", "better_quote_at_end",
        "loss_with_better_quote", "start_has_best", "start_has_best_and_flow",
    ), 0) | {"unknown_reasons": Counter()}


def export_panel(snapshots, destination):
    if digest(ORDER_FILE) != ORDER_SHA256:
        raise ValueError("Order HDF5 SHA-256 differs from the verified local source")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "panel"
        stage.mkdir()
        features = stage / "features.csv"
        labels = stage / "labels.csv"
        summary = {}
        with features.open("w", encoding="utf-8", newline="") as feature_file, \
                labels.open("w", encoding="utf-8", newline="") as label_file:
            feature_writer = csv.DictWriter(feature_file, FEATURE_FIELDS, lineterminator="\n")
            label_writer = csv.DictWriter(label_file, LABEL_FIELDS, lineterminator="\n")
            feature_writer.writeheader()
            label_writer.writeheader()
            for day in DAYS:
                counts = {side: empty_counts() for side in SIDES}
                total = empty_counts()
                for feature, label in panel_rows(day, snapshots):
                    feature_writer.writerow(feature)
                    label_writer.writerow(label)
                    observe(counts[label["side"]], feature, label)
                    observe(total, feature, label)
                summary[day] = {"total": total, **counts}
        manifest = {
            "source": ATTRIBUTION,
            "order_file": ORDER_FILE.name,
            "order_sha256": ORDER_SHA256,
            "continuous_trading": "provisional",
            "continuity_note": (
                "Clock window only. Replay validity and epoch constrain eligibility. "
                "Independent continuous-trading and feed-coverage verification is pending."
            ),
            "file_sha256": {path.name: digest(path) for path in (features, labels)},
            "primary_key": ["day", "t_ns", "side"],
            "feature_views": VIEWS,
            "per_day": summary,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        stage.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "panel")
    args = parser.parse_args()
    destination = args.output.resolve()
    if not destination.is_relative_to(RUN_ROOT) or destination == RUN_ROOT:
        parser.error("Output must be a new directory under private/runs/07C")
    from queuelab.warsaw_book import snapshots

    manifest = export_panel(snapshots, destination)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

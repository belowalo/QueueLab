"""Cross-check a private 07C export against source table spans and 07B snapshots.

Adam Marszałek (2023), WSELOB-2017, Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Transformation: verify reconstructed, prefix-only features and depth-loss labels.
"""

from collections import Counter
import csv
import json
import sys

from export_panel import ORDER_FILE, RUN_ROOT, digest
from queuelab.warsaw_book import snapshots
from queuelab.warsaw_targets import DAYS, KEY, STEP_NS, grid


def verify(panel):
    manifest = json.loads((panel / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest["file_sha256"].items():
        assert digest(panel / name) == checksum
    with (panel / "features.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        feature_fields = set(reader.fieldnames)
        features = list(reader)
    with (panel / "labels.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        assert feature_fields.intersection(reader.fieldnames) == set(KEY)
        labels = list(reader)
    feature_keys = [tuple(row[key] for key in KEY) for row in features]
    label_keys = [tuple(row[key] for key in KEY) for row in labels]
    expected = [(day, str(t), side) for day in DAYS for t in grid(day)[:-1] for side in ("bid", "ask")]
    assert feature_keys == label_keys == expected

    by_key = dict(zip(feature_keys, features, strict=True))
    independently_counted = {day: Counter() for day in DAYS}
    for day in DAYS:
        times = grid(day)
        books = {
            book["t_ns"]: book for book in
            snapshots(day, [times[0] - STEP_NS, *times])
        }
        for row in (label for label in labels if label["day"] == day):
            side, t = row["side"], int(row["t_ns"])
            start, end = books[t], books[t + STEP_NS]
            better_price = max if side == "bid" else min
            initial = start[side + "s"]
            feature = by_key[(day, str(t), side)]
            prior = books[t - STEP_NS]
            if start["valid"]:
                prices = sorted(initial, reverse=side == "bid")[:5]
                for rank, price in enumerate(prices, 1):
                    prefix = f"{side}_{rank}_"
                    orders = initial[price]
                    q = sum(order[0] for order in orders)
                    assert feature[prefix + "price"] == str(price)
                    assert feature[prefix + "size"] == str(q)
                    assert feature[prefix + "count"] == str(len(orders))
                    assert feature[prefix + "age_unknown_count"] == str(
                        sum(opened is None for _, opened in orders)
                    )
                    if prior["valid"] and prior["epoch"] == start["epoch"]:
                        prior_q = sum(order[0] for order in prior[side + "s"].get(price, ()))
                        assert feature[prefix + "net_flow"] == str(q - prior_q)
                    else:
                        assert feature[prefix + "net_flow"] == ""
            if not start["valid"] or not initial or not end["valid"] or start["epoch"] != end["epoch"]:
                assert row["depth_loss"] == row["end_size_at_start_price"] == ""
                assert row["unknown_reason"]
                independently_counted[day]["unknown"] += 1
                continue
            price = better_price(initial)
            q = sum(order[0] for order in initial[price])
            final = end[side + "s"]
            remaining = sum(order[0] for order in final.get(price, ()))
            better = any(better_price(price, candidate) != price for candidate in final)
            loss = int(remaining <= q // 2)
            assert tuple(int(row[key]) for key in (
                "start_price", "start_size", "end_size_at_start_price",
                "better_quote_at_end", "depth_loss",
            )) == (price, q, remaining, int(better), loss)
            assert not row["unknown_reason"]
            independently_counted[day]["loss" if loss else "no_loss"] += 1
            independently_counted[day]["better_quote_at_end"] += better
            independently_counted[day]["loss_with_better_quote"] += loss * better

    sys.path.insert(0, str(ORDER_FILE.parent / "deps"))
    import h5py

    with h5py.File(ORDER_FILE, "r") as orders:
        for day in DAYS:
            times = grid(day)
            archive_times = orders["d" + day]["table"].fields("time")[:]
            assert archive_times[0] < times[0] - STEP_NS and archive_times[-1] >= times[-1]
            bins = {
                int((t - times[0]) // STEP_NS) for t in archive_times
                if times[0] <= t < times[-1]
            }
            totals = manifest["per_day"][day]["total"]
            keys = ("loss", "no_loss", "unknown", "better_quote_at_end", "loss_with_better_quote")
            assert all(totals[key] == independently_counted[day][key] for key in keys)
            print(day, *(f"{key}={totals[key]}" for key in keys),
                  f"message_occupied_windows={len(bins)}/600")
    print(f"Verified {len(labels)} aligned rows. Session phase and completeness remain provisional.")


if __name__ == "__main__":
    verify(RUN_ROOT / "panel")

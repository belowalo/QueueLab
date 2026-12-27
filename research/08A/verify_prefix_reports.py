"""Audit latest reported level totals at every Warsaw panel boundary.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Transforms read-only reports into per-day concordance counts.
"""
from collections import Counter
import json
import sys

from audit import DAYS, PANEL, ROOT, RUN, STEP, digest, frozen_keys, read_csv, require, unique

ORDERS = ROOT / "private/runs/07/PEKAO_lob_2017_zlib.h5"
EXPECTED_ORDERS = "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6"
NAMES = {"bid": "bids", "ask": "asks"}


def top_prices(levels, side):
    return sorted(levels, reverse=side == "bid")[:5]


def report_prefixes(rows, times):
    state = {"bid": {}, "ask": {}}
    offset = 0
    for t_ns in times:
        while offset < len(rows) and rows[offset][1] < t_ns:
            _, _, _, _, _, price, total, _, _, count, side, _, action, scale = rows[offset]
            offset += 1
            if action == b'F':
                state = {"bid": {}, "ask": {}}
            elif price > 0:
                require(scale == 2 and side in (1, 2, 5), "unknown displayed price scale or side")
                state["bid" if side == 1 else "ask"][price * 100] = (total, count)
        yield state


def check_day(day, rows, snapshots, features, labels):
    times = sorted({key[1] for key in frozen_keys((day,))})
    times = [times[0] - STEP, *times, times[-1] + STEP]
    counts = Counter()
    previous = None
    for time, reference, book in zip(times, report_prefixes(rows, times), snapshots(day, times), strict=True):
        require(book["t_ns"] == time and book["valid"] and book["last_event_ns"] < time,
                "invalid shared snapshot prefix")
        counts["lookback_cutoffs" if time == times[0] else "evaluation_cutoffs"] += 1
        for side, name in NAMES.items():
            observed = {price: (sum(q for q, _ in orders), len(orders))
                        for price, orders in book[name].items()}
            reports = reference[side]
            reported_top = top_prices([price for price, pair in reports.items() if pair != (0, 0)], side)
            observed_top = top_prices(observed, side)
            top = set(reported_top) | set(observed_top)
            for price in observed.keys() | reports.keys():
                actual = observed.get(price, (0, 0))
                reported = reports.get(price, (0, 0))
                where = "top_five" if price in top else "deeper"
                counts[f"{where}_level_comparisons"] += 1
                counts[f"{where}_level_mismatches"] += actual != reported
                if where == "deeper" and actual == reported == (0, 0):
                    counts["deeper_empty_history_comparisons"] += 1
            if (day, time, side) in features:
                row = features[day, time, side]
                for rank, price in enumerate(reported_top, 1):
                    stem = f"{side}_{rank}_"
                    require(int(row[stem + "price"]) == price, "07C top-five price mismatch")
                    require((int(row[stem + "size"]), int(row[stem + "count"])) == reports[price],
                            "07C top-five size/count mismatch")
                    old_volume = previous[side].get(price, (0, 0))[0]
                    require(int(row[stem + "net_flow"]) == reports[price][0] - old_volume,
                            "07C trailing flow differs from reports")
                    counts["panel_top_five_levels"] += 1
            if (day, time - STEP, side) in labels:
                label = labels[day, time - STEP, side]
                price = int(label["start_price"])
                volume = reports.get(price, (0, 0))[0]
                require(volume == int(label["end_size_at_start_price"]), "07C label endpoint differs from report")
                require(int(label["depth_loss"]) == (2 * volume <= int(label["start_size"])),
                        "07C endpoint outcome differs from report")
                better = reported_top[0] > price if side == "bid" else reported_top[0] < price
                require(int(label["better_quote_at_end"]) == better, "07C better-quote flag differs from report")
                counts["label_endpoints"] += 1
        previous = {side: levels.copy() for side, levels in reference.items()}
    return dict(counts)


def main():
    from queuelab.warsaw_book import snapshots

    manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
    require(digest(ORDERS) == manifest["order_sha256"] == EXPECTED_ORDERS, "unexpected source archive digest")
    for name in ("features.csv", "labels.csv"):
        require(digest(PANEL / name) == manifest["file_sha256"][name], f"unexpected panel digest for {name}")
    _, features = read_csv(PANEL / "features.csv")
    _, labels = read_csv(PANEL / "labels.csv")
    features, labels = unique(features, "features"), unique(labels, "labels")
    sys.path.insert(0, str(ORDERS.parent / "deps"))
    import h5py

    summary = {
        "source": manifest["source"],
        "audit_changes": "Latest strict-prefix reported size/count concordance with replay and frozen labels.",
        "order_sha256": EXPECTED_ORDERS,
        "days": {},
    }
    with h5py.File(ORDERS, "r") as data:
        for day in DAYS:
            summary["days"][day] = check_day(
                day, data[f"d{day}"]["table"][:].tolist(), snapshots, features, labels
            )
            print(day, summary["days"][day], flush=True)
    result = summary["days"].values()
    (RUN / "prefix_reports.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    require(all(day["top_five_level_mismatches"] == day["deeper_level_mismatches"] == 0 for day in result),
            "latest reported totals differ from replay at a requested cutoff")


if __name__ == "__main__":
    main()

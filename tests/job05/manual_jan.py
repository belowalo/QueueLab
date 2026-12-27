"""Independent first-hour manual worksheet for twenty consecutive BTC transitions."""

import csv
from decimal import Decimal
import gzip
from itertools import groupby, islice, takewhile
from pathlib import Path

from queuelab import book, ingest, replay
from queuelab.pilot.__main__ import write

RAW = Path("private/raw/pilot")
DAY = "2024-01-01"
SYM = "BTCUSDT"
DEPTH = RAW / "incremental_book_L2" / DAY / f"{SYM}.csv.gz"
TRADES = RAW / "trades" / DAY / f"{SYM}.csv.gz"
HOUR_END = 1704070800000000


def scaled(value):
    units = Decimal(value) * 100_000_000
    if units != int(units):
        raise ValueError("worksheet quantity loses precision")
    return int(units)


def worksheet():
    maps = {"bid": {}, "ask": {}}
    touches = []
    depths = []
    with gzip.open(DEPTH, "rt", newline="") as stream:
        raw = csv.DictReader(stream)
        groups = groupby(enumerate(raw, 1), lambda item: int(item[1]["local_timestamp"]))
        in_snapshot = False
        for when, rows in islice(groups, 21):
            edits = []
            for ordinal, row in rows:
                snapshot = row["is_snapshot"] == "true"
                if snapshot and not in_snapshot:
                    maps = {"bid": {}, "ask": {}}
                in_snapshot = snapshot
                side = row["side"]
                px, qty = scaled(row["price"]), scaled(row["amount"])
                if qty:
                    maps[side][px] = qty
                else:
                    maps[side].pop(px, None)
                edits.append((ordinal, side, px, qty))
            touches.append({side: sorted(levels.items(), reverse=side == "bid")[0]
                            for side, levels in maps.items()})
            depths.append(dict(local_us=when, edits=edits, maps={side: levels.copy()
                                                                for side, levels in maps.items()}))
    assert len(depths) == 21 and depths[-1]["local_us"] < HOUR_END
    with gzip.open(TRADES, "rt", newline="") as stream:
        raw = csv.DictReader(stream)
        trades = []
        for ordinal, row in enumerate(raw, 1):
            when = int(row["local_timestamp"])
            if when > depths[-1]["local_us"]:
                break
            if when > depths[0]["local_us"]:
                trades.append(dict(row=ordinal, local_us=when, side=row["side"],
                                   px=scaled(row["price"]), qty=scaled(row["amount"])))
    reference = list(islice(book.iter_books(ingest.iter_changes(DEPTH)), 21))
    prefix = takewhile(lambda trade: trade["local_us"] <= depths[-1]["local_us"], ingest.iter_trades(TRADES))
    audit = {row["batch"]: row for row in replay.reconcile_intervals(reference, prefix)
             if row["batch"] is not None}
    checked = []
    row_to_batch = {}
    for index, current in enumerate(depths):
        expected = reference[index]
        assert expected["local_us"] == current["local_us"]
        for side, levels in current["maps"].items():
            assert list(expected[side + "s"]) == sorted(levels.items(), reverse=side == "bid")[:10]
        if not index:
            continue
        prior = depths[index - 1]
        prints = [row for row in trades if prior["local_us"] < row["local_us"] <= current["local_us"]]
        control = audit[index + 1]
        assert not control["reason"]
        batch = dict(batch=index + 1, local_us=current["local_us"], edits=current["edits"],
                     prints=prints, touches=[])
        for side, aggressor in (("bid", "sell"), ("ask", "buy")):
            px, q = touches[index - 1][side]
            next_qty = current["maps"][side].get(px, 0)
            at_touch = [row for row in prints if row["side"] == aggressor and row["px"] == px]
            trade_qty = sum(row["qty"] for row in at_touch)
            matched = min(q, trade_qty)
            change_after_trade = next_qty - (q - matched)
            entry = dict(side=side, px=px, q=q, q_next=next_qty, T=trade_qty, M=matched,
                         U=trade_qty - matched, C=max(0, -change_after_trade),
                         A=max(0, change_after_trade))
            assert entry == next(touch for touch in control["touches"] if touch["side"] == side)
            assert q - entry["M"] - entry["C"] + entry["A"] == next_qty
            batch["touches"].append(entry)
        for row in prints:
            assert row["row"] not in row_to_batch
            row_to_batch[row["row"]] = index + 1
        batch["unmatched"] = sum(row["qty"] for row in prints) - sum(t["T"] for t in batch["touches"])
        assert batch["unmatched"] == control["unmatched_qty"]
        checked.append(batch)
    assert len(row_to_batch) == len(trades)
    return checked


if __name__ == "__main__":
    rows = worksheet()
    write(Path("private/pilot/jan-btc-20-batches.json"), rows)
    print(f"{len(rows)} transitions, {sum(len(row['edits']) for row in rows)} depth updates, "
          f"{sum(len(row['prints']) for row in rows)} prints, "
          f"{sum(touch['T'] > 0 for row in rows for touch in row['touches'])} nonempty at-touch cells")

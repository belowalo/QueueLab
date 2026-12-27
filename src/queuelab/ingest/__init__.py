"""Streaming QueueLab v1 adapters for Binance Tardis gzip CSVs."""

import csv
import gzip
import re
from datetime import date, timedelta

HEADERS = {
    feed: ("exchange", "symbol", "timestamp", "local_timestamp", field,
           "side", "price", "amount")
    for feed, field in (("trades", "id"), ("incremental_book_L2", "is_snapshot"))
}
DAY_US = 86_400_000_000
EPOCH = date(1970, 1, 1)
MAX_I64 = 2**63 - 1
INTEGER = re.compile(r"-?[0-9]+").fullmatch
DECIMAL = re.compile(r"([0-9]+)(?:\.([0-9]+))?").fullmatch


def _clock(value):
    if not INTEGER(value):
        raise ValueError("invalid integer clock")
    result = int(value)
    if not -MAX_I64 - 1 <= result <= MAX_I64:
        raise ValueError("clock exceeds int64")
    return result


def _scaled(value):
    match = DECIMAL(value)
    if match is None:
        raise ValueError("invalid nonnegative decimal")
    whole, fraction = match.groups()
    fraction = (fraction or "").rstrip("0")
    if len(fraction) > 8:
        raise ValueError("amount cannot be represented at scale 1e-8")
    result = int(whole) * 100_000_000 + int(fraction.ljust(8, "0"))
    if result > MAX_I64:
        raise ValueError("scaled amount exceeds int64")
    return result


def _iterate(path, feed):
    trades = feed == "trades"
    sides = ("buy", "sell") if trades else ("bid", "ask")
    seen = {}
    identity = None
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != HEADERS[feed]:
            raise ValueError(f"{path}: unexpected {feed} header")
        for row, fields in enumerate(reader, 1):
            try:
                venue, symbol, timestamp, receipt, flag, side, price, amount = fields
                exchange_us, local_us = _clock(timestamp), _clock(receipt)
                partition = (symbol, local_us // DAY_US)
                if identity is None:
                    identity = partition
                    day = (EPOCH + timedelta(days=partition[1])).isoformat()
                if venue != "binance" or symbol not in ("BTCUSDT", "ETHUSDT") or partition != identity:
                    raise ValueError("unexpected venue, symbol or local UTC partition")
                if side not in sides:
                    raise ValueError("unexpected side")
                px, qty = _scaled(price), _scaled(amount)
                if not px or (trades and not qty):
                    raise ValueError("zero price or zero trade quantity")
                record = dict(symbol=symbol, day=day, row=row, exchange_us=exchange_us,
                              local_us=local_us, side=side, px=px, qty=qty)
                if trades:
                    if not flag:
                        raise ValueError("missing trade ID")
                    payload = (exchange_us, side, px, qty)
                    if seen.setdefault(flag, payload) != payload:
                        raise ValueError("conflicting duplicate trade ID")
                    record["trade_id"] = flag
                else:
                    if flag not in ("true", "false"):
                        raise ValueError("invalid snapshot flag")
                    record["snapshot"] = flag == "true"
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}: row {row}: {exc}") from exc
            yield record


def iter_changes(path):
    """Yield depth updates in file order. Zero quantity deletes a level."""
    return _iterate(path, "incremental_book_L2")


def iter_trades(path):
    """Yield prints in file order, preserving repeated IDs with identical payload."""
    return _iterate(path, "trades")

import json
from fractions import Fraction
from pathlib import Path

from queuelab import replay

DAY = "2024-01-01"
SYMBOL = "BTCUSDT"
SECOND = 1_000_000


def book(us, batch, bids=((100, 10),), asks=((102, 10),), *, changes=(), epoch=1,
         valid=True, reason=""):
    return dict(symbol=SYMBOL, day=DAY, epoch=epoch, batch=batch, local_us=us,
                exchange_min_us=us, exchange_max_us=us, row_first=batch, row_last=batch,
                bids=bids, asks=asks, changes=changes, valid=valid, reason=reason)


def decision(side="buy", size=1):
    return dict(symbol=SYMBOL, day=DAY, t_us=0, side=side, epoch=1, input_end_us=-1,
                batch=1, age_us=1, size=size, bid_px=100, ask_px=102, mid2=202,
                eligible=True, reason="")


def trade(us, row=1, qty=5, px=100, side="sell"):
    return dict(symbol=SYMBOL, day=DAY, row=row, exchange_us=us, local_us=us,
                trade_id=str(row), side=side, px=px, qty=qty)


def golden():
    books = [
        book(-1, 1), book(100_000, 2),
        book(200_000, 3, bids=((100, 18),), changes=(("bid", 100, 18),)),
        book(300_000, 4, changes=(("bid", 100, 10),)),
        book(400_000, 5, bids=((100, 5),), changes=(("bid", 100, 5),)),
        book(500_000, 6, bids=((100, 5),), asks=((104, 10),),
             changes=(("ask", 102, 0), ("ask", 104, 10))),
        book(600_000, 7, bids=((100, 5),), asks=((104, 10),)),
        book(1_600_000, 8, bids=((100, 5),), asks=((104, 10),)),
    ]
    return decision(), books, [trade(400_000)]


def exact_json(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    d, books, trades = golden()
    options = dict(horizon_s=0.4)
    outcomes = replay.evaluate(d, books, trades, **options)
    fixture = dict(decision=d, books=books, trades=trades, options=options,
                   outcomes=[outcome for outcome in outcomes if outcome["action"] == "join"])
    Path(__file__).with_name("golden_trace.json").write_text(
        json.dumps(fixture, default=exact_json, indent=2) + "\n", encoding="utf-8"
    )

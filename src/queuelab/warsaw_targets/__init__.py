"""Matched prefix features and fixed-price displayed depth loss for WSELOB-2017.

Source: Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
Transformation: reconstructed order states become 30-second panel features and
fixed-price depth comparisons. No trade records enter either view.
"""

from datetime import datetime, timedelta, timezone
from statistics import median

SECOND_NS = 1_000_000_000
STEP_NS = 30 * SECOND_NS
DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
SIDES = ("bid", "ask")
KEY = ("day", "t_ns", "side")
LEVELS = range(1, 6)
BASE = ("spread", "imbalance_l1", "imbalance_l5") + tuple(
    f"{side}_{rank}_{field}"
    for side in SIDES
    for rank in LEVELS
    for field in ("price", "size", "net_flow")
)
COUNTS = tuple(f"{side}_{rank}_count" for side in SIDES for rank in LEVELS)
DETAIL = tuple(
    f"{side}_{rank}_{field}"
    for side in SIDES
    for rank in LEVELS
    for field in (
        "concentration", "largest_share", "age_unknown_count",
        "age_min_s", "age_median_s", "age_max_s", "age_mean_s",
    )
)
VIEWS = {
    "constant": (),
    "aggregate": BASE,
    "aggregate_with_count": BASE + COUNTS,
    "order_aware": BASE + COUNTS + DETAIL,
}
FEATURE_FIELDS = KEY + VIEWS["order_aware"]
LABEL_FIELDS = KEY + (
    "depth_loss", "better_quote_at_end", "start_price", "start_size",
    "end_size_at_start_price", "unknown_reason",
)


def grid(day):
    """600 prediction times and the final endpoint, as integer UTC nanoseconds."""
    if day not in DAYS:
        raise ValueError(f"Day outside Warsaw development set: {day!r}")
    start = datetime.strptime(day, "%Y%m%d").replace(
        hour=10, tzinfo=timezone(timedelta(hours=1)),
    )
    start_ns = int(start.timestamp()) * SECOND_NS
    return range(start_ns, start_ns + 601 * STEP_NS, STEP_NS)


def _levels(book, side):
    return book[side + "s"]


def _prices(levels, side):
    return sorted(levels, reverse=side == "bid")


def _size(orders):
    return sum(quantity for quantity, _ in orders)


def _imbalance(bid, ask):
    return (bid - ask) / (bid + ask) if bid + ask else None


def _check_prefix(book):
    last_event = book["last_event_ns"]
    if last_event is not None and last_event >= book["t_ns"]:
        raise ValueError("Snapshot includes an event at or after its cutoff")


def _order_detail(orders, size, t_ns):
    ages = [t_ns - opened for _, opened in orders if opened is not None]
    if ages and min(ages) <= 0:
        raise ValueError("Snapshot exposes an opening time at or after its cutoff")
    quantities = [quantity for quantity, _ in orders]
    return {
        "count": len(orders),
        "concentration": sum(q * q for q in quantities) / (size * size) if size else None,
        "largest_share": max(quantities) / size if size else None,
        "age_unknown_count": len(orders) - len(ages),
        "age_min_s": min(ages) / SECOND_NS if ages else None,
        "age_median_s": median(ages) / SECOND_NS if ages else None,
        "age_max_s": max(ages) / SECOND_NS if ages else None,
        "age_mean_s": sum(ages) / (len(ages) * SECOND_NS) if ages else None,
    }


def feature_values(start, previous=None):
    """One start-time feature vector shared by the two side-specific rows.

    Net flow is signed net displayed-size change at each current top-five price
    over the preceding 30 seconds, reconstructed by differencing snapshots.
    """
    _check_prefix(start)
    if previous is not None:
        _check_prefix(previous)
        if previous["t_ns"] + STEP_NS != start["t_ns"]:
            raise ValueError("Flow snapshots must be exactly 30 seconds apart")
    values = dict.fromkeys(VIEWS["order_aware"])
    if not start["valid"]:
        return values
    flow_known = (
        previous is not None and previous["valid"]
        and previous["epoch"] == start["epoch"]
    )
    for side in SIDES:
        levels = _levels(start, side)
        prices = _prices(levels, side)[:5]
        for rank in LEVELS:
            prefix = f"{side}_{rank}_"
            price = prices[rank - 1] if rank <= len(prices) else None
            orders = levels.get(price, ())
            size = _size(orders)
            values[prefix + "price"] = price
            values[prefix + "size"] = size
            if flow_known and price is not None:
                old_size = _size(_levels(previous, side).get(price, ()))
                values[prefix + "net_flow"] = size - old_size
            for name, value in _order_detail(orders, size, start["t_ns"]).items():
                values[prefix + name] = value
    bid, ask = values["bid_1_price"], values["ask_1_price"]
    if bid is not None and ask is not None:
        values["spread"] = ask - bid
    values["imbalance_l1"] = _imbalance(values["bid_1_size"], values["ask_1_size"])
    values["imbalance_l5"] = _imbalance(
        sum(values[f"bid_{rank}_size"] for rank in LEVELS),
        sum(values[f"ask_{rank}_size"] for rank in LEVELS),
    )
    return values


def label_values(start, end, side):
    """Compare end depth at the start's best price in the same valid epoch."""
    if side not in SIDES:
        raise ValueError(f"Unknown side: {side!r}")
    _check_prefix(start)
    _check_prefix(end)
    if start["t_ns"] + STEP_NS != end["t_ns"]:
        raise ValueError("Label snapshots must be exactly 30 seconds apart")
    values = dict.fromkeys(LABEL_FIELDS[len(KEY):])
    if not start["valid"]:
        values["unknown_reason"] = f"invalid_start:{start['reason'] or 'unspecified'}"
        return values
    start_levels = _levels(start, side)
    if not start_levels:
        values["unknown_reason"] = "empty_start_side"
        return values
    price = _prices(start_levels, side)[0]
    quantity = _size(start_levels[price])
    values.update(start_price=price, start_size=quantity)
    if not end["valid"]:
        values["unknown_reason"] = f"invalid_end:{end['reason'] or 'unspecified'}"
        return values
    if start["epoch"] != end["epoch"]:
        values["unknown_reason"] = "epoch_change"
        return values
    end_levels = _levels(end, side)
    end_quantity = _size(end_levels.get(price, ()))
    end_prices = _prices(end_levels, side)
    better = bool(end_prices) and (
        end_prices[0] > price if side == "bid" else end_prices[0] < price
    )
    values.update(
        depth_loss=int(2 * end_quantity <= quantity),
        better_quote_at_end=int(better),
        end_size_at_start_price=end_quantity,
    )
    return values


def panel_rows(day, snapshots):
    """Yield paired feature and label rows. The exporter writes separate tables."""
    times = grid(day)
    requested = range(times.start - STEP_NS, times.stop, STEP_NS)
    books = iter(snapshots(day, requested))

    def read(expected):
        book = next(books, None)
        if book is None or book["t_ns"] != expected:
            raise ValueError(f"Snapshot sequence does not match request at {expected}")
        return book

    previous = read(requested.start)
    start = read(times.start)
    for edge in times[1:]:
        values = feature_values(start, previous)
        end = read(edge)
        for side in SIDES:
            key = dict(day=day, t_ns=start["t_ns"], side=side)
            yield key | values, key | label_values(start, end, side)
        previous, start = start, end
    if next(books, None) is not None:
        raise ValueError("Snapshot adapter returned extra rows")

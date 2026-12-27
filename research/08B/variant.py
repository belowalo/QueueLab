"""Cache unchanged tuples in strict-prefix WSELOB-2017 book snapshots.

Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
"""
from queuelab.warsaw_book import _Replay, _age_start, _iter_snapshots, _read_day


def _order_sort_key(pair):
    quantity, opened = pair
    return quantity, -1 if opened is None else opened


class _CachedReplay(_Replay):
    def __init__(self, age_start_ns):
        super().__init__(age_start_ns)
        self._level_tuples = {}

    def _remove(self, key):
        order = super()._remove(key)
        if order is not None:
            self._level_tuples.pop(order.level, None)
        return order

    def _insert(self, key, order):
        super()._insert(key, order)
        self._level_tuples.pop(order.level, None)

    def _reset(self):
        super()._reset()
        self._level_tuples.clear()

    def snapshot(self, time):
        sides = {1: {}, 2: {}}
        for level, orders in sorted(self.levels.items()):
            values = self._level_tuples.get(level)
            if values is None:
                pairs = ((order.quantity, order.opened_ns) for order in orders.values())
                values = tuple(sorted(pairs, key=_order_sort_key))
                self._level_tuples[level] = values
            side, price = level
            sides[side][price] = values

        bids, asks = sides[1], sides[2]
        # Mirror 07B validity precedence. The parity tests cover these branches.
        reason = self.feed_issue
        if reason is None:
            if self.last_event_ns is None:
                reason = "no_observed_events"
            elif self.initializing:
                reason = "initializing"
            elif self.lifecycle_uncertainty:
                reason = "unresolved_lifecycle"
            elif self.aggregate_uncertainty:
                reason = "unresolved_reported_level"
            elif bids and asks and max(bids) >= min(asks):
                reason = "locked_or_crossed"
        return {
            "t_ns": time,
            "epoch": self.epoch,
            "valid": reason is None,
            "reason": reason,
            "last_event_ns": self.last_event_ns,
            "bids": bids,
            "asks": asks,
        }


def snapshots(day, times_ns):
    """Experimental drop-in for the 07B interface."""
    rows = _read_day(day)
    yield from _iter_snapshots(rows, times_ns, _CachedReplay(_age_start(day)))


"""Collector-clock replay of virtual orders on an immutable L2 history."""

from bisect import bisect_left
from fractions import Fraction

RULES = ("front", "proportional", "back")
_SECOND = 1_000_000
_STALE_US = 2 * _SECOND
_MARKOUT_US = _SECOND
_SIDE_LEVELS = {"bid": "bids", "ask": "asks"}
_AGGRESSOR = {"bid": "sell", "ask": "buy"}


def _volumes(q, q_next, trade_qty):
    matched = min(trade_qty, q)
    net = q_next - q + matched
    return dict(M=matched, U=trade_qty - matched, C=max(-net, 0), A=max(net, 0))


def transition(q, q_next, trade_qty, ahead, remaining, rule, *, excess="behind"):
    """Reconcile one interval and advance a tag. Proportional quantities are exact.

    excess='all_eligible' puts U units of temporary replenishment behind the
    tag before the print. The extra U is consumed in the same interval.
    """
    if rule not in RULES or excess not in ("behind", "all_eligible"):
        raise ValueError("unknown queue rule or excess scenario")
    if not (0 <= ahead <= q and min(q_next, trade_qty, remaining) >= 0):
        raise ValueError("invalid queue quantities")
    volumes = _volumes(q, q_next, trade_qty)
    matched, cancelled = volumes["M"], volumes["C"]
    eligible = trade_qty if excess == "all_eligible" else matched
    fill = min(remaining, max(0, eligible - ahead))
    ahead = max(0, ahead - matched)
    surviving = q - matched
    if rule == "front":
        removed = min(cancelled, ahead)
    elif rule == "back":
        removed = max(0, cancelled - (surviving - ahead))
    else:
        removed = Fraction(cancelled * ahead, surviving) if cancelled and ahead else 0
    ahead -= removed
    assert 0 <= ahead <= q_next
    return dict(ahead=ahead, remaining=remaining - fill, fill=fill, **volumes)


def _check_ties(ties):
    if ties not in ("prints_first", "depth_first"):
        raise ValueError("unknown tie convention")


def _partition(record):
    return record["symbol"], record["day"]


def _interruption(previous, current):
    if current["epoch"] != previous["epoch"]:
        return "reset"
    if not current["valid"]:
        return current["reason"] or "invalid_book"
    if current["local_us"] - previous["local_us"] > _STALE_US:
        return "stale"
    return ""


def _intervals(first, books, trades, shift_us, ties):
    """Walk each feed once. Groups include explicitly unpaired edge prints."""
    partition = _partition(first)
    prints = iter(trades)
    pending = next(prints, None)

    def before_boundary(trade, boundary):
        shifted = trade["local_us"] + shift_us
        return shifted < boundary or (ties == "prints_first" and shifted == boundary)

    def take(boundary):
        nonlocal pending
        while pending is not None and (boundary is None or before_boundary(pending, boundary)):
            if _partition(pending) != partition:
                raise ValueError("replay inputs must share one symbol and UTC day")
            trade = pending
            pending = next(prints, None)
            yield trade

    if pending is not None and before_boundary(pending, first["local_us"]):
        yield None, first, take(first["local_us"])
    previous = first
    for current in books:
        if _partition(current) != partition:
            raise ValueError("replay inputs must share one symbol and UTC day")
        if current["local_us"] <= previous["local_us"]:
            raise ValueError("book batches must be strictly ordered by receipt time")
        yield previous, current, take(current["local_us"])
        previous = current
    if pending is not None:
        yield previous, None, take(None)


def _level(book, side, price, previous_qty=0):
    """Carry a known off-screen level forward using absolute updates."""
    for px, qty in book[_SIDE_LEVELS[side]]:
        if px == price:
            return qty
    for update_side, px, qty in reversed(book["changes"]):
        if update_side == side and px == price:
            return qty
    return previous_qty


def reconcile_intervals(books, trades, *, shift_us=0, ties="prints_first"):
    """Yield an independent two-touch audit from one day's ordered streams.

    Each row has 'touches' with side, px, q, q_next, T, M, U, C, A,
    plus unmatched_qty and total_trade_qty. Boundaries without two continuous
    valid books retain volume, with no matched support across the boundary.
    """
    _check_ties(ties)
    books = iter(books)
    first = next(books, None)
    if first is None:
        total = sum(trade["qty"] for trade in trades)
        if total:
            yield dict(previous_batch=None, batch=None, previous_us=None, local_us=None,
                       reason="no_books", touches=[], unmatched_qty=total, total_trade_qty=total)
        return

    for previous, current, prints in _intervals(first, books, trades, shift_us, ties):
        touches = {}
        reason = "edge" if previous is None or current is None else (
            _interruption(previous, current) if previous["valid"] else "invalid_previous"
        )
        if previous is not None and previous["valid"]:
            for side, levels in _SIDE_LEVELS.items():
                px, q = previous[levels][0]
                q_next = None if reason else _level(current, side, px, q)
                touches[_AGGRESSOR[side], px] = dict(side=side, px=px, q=q, q_next=q_next, T=0)
        unmatched = 0
        for trade in prints:
            touch = touches.get((trade["side"], trade["px"]))
            if touch is None:
                unmatched += trade["qty"]
            else:
                touch["T"] += trade["qty"]
        for touch in touches.values():
            if reason:
                touch.update(M=0, U=touch["T"], C=None, A=None)
            else:
                touch.update(_volumes(touch["q"], touch["q_next"], touch["T"]))
        yield dict(previous_batch=previous["batch"] if previous else None,
                   batch=current["batch"] if current else None,
                   previous_us=previous["local_us"] if previous else None,
                   local_us=current["local_us"] if current else None, reason=reason,
                   touches=list(touches.values()), unmatched_qty=unmatched,
                   total_trade_qty=unmatched + sum(touch["T"] for touch in touches.values()))


def _sweep(remaining, levels, book, trace, executions, reason):
    for px, displayed in levels:
        qty = min(remaining, displayed)
        if qty:
            executions.append((book["local_us"], px, qty))
            trace.append(dict(event="sweep", local_us=book["local_us"], batch=book["batch"],
                              px=px, qty=qty, reason=reason))
            remaining -= qty
        if remaining == 0:
            break
    return remaining


def evaluate(decision, books, trades, *, shift_us=0, ties="prints_first",
             horizon_s=5, send_us=100_000, cancel_us=100_000, fee_bp=1,
             through_price="sweep", excess="behind"):
    """Return paired cross/join outcomes, using the fixed decision eligibility.

    Both feeds are ordered by receipt in a single symbol/day. Books start at
    the decision's as-of batch. Supply trade padding for the chosen shift
    and books through the latest execution and its one-second markout.
    """
    if not decision["eligible"]:
        return []
    _check_ties(ties)
    if through_price not in ("sweep", "fill") or excess not in ("behind", "all_eligible"):
        raise ValueError("unknown through-price or excess scenario")
    horizon_us = Fraction(str(horizon_s)) * _SECOND
    if horizon_us.denominator != 1 or min(horizon_us, send_us, cancel_us) < 0:
        raise ValueError("latencies and horizon must be nonnegative whole microseconds")
    if decision["size"] <= 0 or decision["side"] not in ("buy", "sell") or decision["mid2"] <= 0:
        raise ValueError("invalid eligible decision")

    size = decision["size"]
    sign = 1 if decision["side"] == "buy" else -1
    rest_side, take_side = ("bid", "ask") if sign == 1 else ("ask", "bid")
    rest_levels, take_levels = _SIDE_LEVELS[rest_side], _SIDE_LEVELS[take_side]
    price = decision[f"{rest_side}_px"]
    arrival_target = decision["t_us"] + send_us
    arrival_us = expiry_us = None
    cross_trace, cross_executions = [], []
    joins = {rule: dict(ahead=0, remaining=size, passive=0, trace=[], executions=[])
             for rule in RULES}
    active = set()
    cancel_target = None
    cancel_reason = ""
    level_lost = False
    q = 0
    failure = ""
    last_us = decision["t_us"]
    midpoints = []
    latest_mark = None

    books = iter(books)
    first = next(books, None)
    if first is None:
        failure = "end_of_file"
    elif (not first["valid"] or _partition(first) != _partition(decision)
          or first["epoch"] != decision["epoch"] or first["batch"] != decision["batch"]
          or first["local_us"] >= decision["t_us"]):
        raise ValueError("books must start with the valid strict as-of batch")
    else:
        for previous, book, prints in _intervals(first, books, trades, shift_us, ties):
            if previous is None:
                for _ in prints:
                    pass
                continue
            if book is None:
                break
            last_us = book["local_us"]
            failure = _interruption(previous, book)
            if failure:
                break
            opposite = book[take_levels]
            through = False
            if arrival_us is None:
                if last_us >= arrival_target:
                    arrival_us = last_us
                    expiry_us = last_us + int(horizon_us)
                    arrival = dict(event="arrival", local_us=last_us, batch=book["batch"],
                                   requested_us=arrival_target)
                    cross_trace.append(arrival.copy())
                    if _sweep(size, opposite, book, cross_trace, cross_executions, "cross"):
                        failure = "insufficient_depth"
                        break
                    best_px, q = book[rest_levels][0]
                    for rule, join in joins.items():
                        join["trace"].append(arrival.copy())
                        if best_px == price:
                            join["ahead"] = q
                            active.add(rule)
                            join["trace"].append(dict(event="join", local_us=last_us,
                                                      batch=book["batch"], px=price, ahead=q))
                        else:
                            join["remaining"] = _sweep(
                                size, opposite, book, join["trace"], join["executions"], "missed_join"
                            )
            elif active and not level_lost:
                at_price = 0
                through = sign * (opposite[0][0] - price) <= 0
                for trade in prints:
                    if trade["side"] == _AGGRESSOR[rest_side]:
                        distance = sign * (trade["px"] - price)
                        if distance == 0:
                            at_price += trade["qty"]
                        elif distance < 0:
                            through = True
                q_next = _level(book, rest_side, price, q)
                # All matched same-price flow is applied before an ambiguous
                # through-price event within the same atomic interval.
                for rule in RULES:
                    if rule not in active:
                        continue
                    join = joins[rule]
                    step = transition(q, q_next, at_price, join["ahead"], join["remaining"],
                                      rule, excess=excess)
                    join["ahead"] = step["ahead"]
                    join["remaining"] = step["remaining"]
                    join["trace"].append(dict(event="transition", local_us=last_us,
                                              previous_batch=previous["batch"], batch=book["batch"],
                                              px=price, q=q, q_next=q_next, T=at_price, **step))
                    fill = step["fill"]
                    ambiguous = q_next == 0 and step["C"] > 0
                    if (through or ambiguous) and q and join["remaining"] and through_price == "fill":
                        extra = join["remaining"]
                        fill += extra
                        join["remaining"] = 0
                        join["trace"].append(dict(event="through_fill", local_us=last_us,
                                                  batch=book["batch"], px=price, qty=extra,
                                                  reason="through_price" if through else "disappearance"))
                    if fill:
                        join["passive"] += fill
                        join["executions"].append((last_us, price, fill))
                    if join["remaining"] == 0:
                        active.remove(rule)
                q = q_next
                level_lost = q == 0
            if active:
                if cancel_target is None:
                    request_us = expiry_us
                    cancel_reason = "expiry"
                    if last_us < expiry_us and (through or level_lost):
                        request_us = last_us
                        cancel_reason = "through_price" if through else "disappearance"
                    if request_us <= last_us:
                        cancel_target = request_us + cancel_us
                        for rule in RULES:
                            if rule in active:
                                joins[rule]["trace"].append(dict(
                                    event="cancel_requested", local_us=last_us, batch=book["batch"],
                                    requested_us=request_us, effective_target_us=cancel_target,
                                    reason=cancel_reason))
                if cancel_target is not None and last_us >= cancel_target:
                    for rule in RULES:
                        if rule not in active:
                            continue
                        join = joins[rule]
                        join["remaining"] = _sweep(join["remaining"], opposite, book,
                                                   join["trace"], join["executions"], cancel_reason)
                        if join["remaining"]:
                            failure = "insufficient_depth"
                    active.clear()
            for _ in prints:
                pass
            if failure:
                break
            if arrival_us is not None:
                bid_px = book["bids"][0][0]
                ask_px = book["asks"][0][0]
                midpoints.append((last_us, bid_px + ask_px))
                if not active:
                    if latest_mark is None:
                        latest_execution = max(
                            [cross_executions[-1][0]]
                            + [join["executions"][-1][0] for join in joins.values() if join["executions"]]
                        )
                        latest_mark = latest_execution + _MARKOUT_US
                    if last_us >= latest_mark:
                        break
        if not failure and (latest_mark is None or last_us < latest_mark):
            failure = "end_of_file"

    fee = Fraction(str(fee_bp))

    def outcome(action, rule, trace, executions, passive):
        swept = sum(qty for _, _, qty in executions) - passive
        vwap = cost = markout = None
        if not failure:
            assert passive + swept == size
            notional = sum(px * qty for _, px, qty in executions)
            vwap = Fraction(notional, size)
            mid2 = decision["mid2"]
            cost = 10_000 * sign * (2 * vwap - mid2) / mid2 + fee
            marked = 0
            for when, px, qty in executions:
                index = bisect_left(midpoints, (when + _MARKOUT_US,))
                marked += qty * (midpoints[index][1] - 2 * px)
            markout = Fraction(10_000 * sign * marked, size * mid2)
        return dict(decision, action=action, rule=rule, arrival_us=arrival_us, expiry_us=expiry_us,
                    fill_qty=passive, sweep_qty=swept, vwap=vwap, fee_bp=fee_bp, cost_bp=cost,
                    markout_bp=markout, censor_reason=failure,
                    label_ready_us=None if failure else last_us, trace=trace)

    outcomes = []
    for rule, join in joins.items():
        outcomes.append(outcome("cross", rule, [step.copy() for step in cross_trace],
                                cross_executions, 0))
        outcomes.append(outcome("join", rule, join["trace"], join["executions"], join["passive"]))
    return outcomes

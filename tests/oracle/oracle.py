"""Exact tiny-state oracle, independent of QueueLab."""
import json
from fractions import Fraction
from math import comb, lcm
from pathlib import Path

CARDS = json.loads(Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8"))
RULES = CARDS["rules"]


def allocations(ahead, behind, canceled):
    return {
        x: comb(ahead, x) * comb(behind, canceled - x)
        for x in range(ahead + 1)
        if 0 <= canceled - x <= behind
    }


def transition(q, q_next, trade, ahead, remaining, rule):
    matched = min(q, trade)
    forwarded = min(ahead, matched)
    fill = min(remaining, matched - forwarded)
    ahead -= forwarded
    behind = q - matched - ahead
    adjustment = q_next - (q - matched)
    canceled, added = max(0, -adjustment), max(0, adjustment)
    unit = lcm(Fraction(ahead).denominator, Fraction(behind).denominator)
    weights = allocations(int(ahead * unit), int(behind * unit), canceled * unit)
    if rule == "front":
        removed = Fraction(max(weights), unit)
    elif rule == "back":
        removed = Fraction(min(weights), unit)
    else:
        removed = Fraction(sum(x * n for x, n in weights.items()), unit * sum(weights.values()))
    return dict(ahead=ahead - removed, remaining=remaining - fill, fill=fill,
                M=matched, U=trade - matched, C=canceled, A=added)


def shortfall(side, executions):
    vwap = Fraction(sum(qty * price for qty, price in executions), sum(qty for qty, _ in executions))
    return (vwap - 10_000) * (1 if side == "buy" else -1) + 1


def reversal(cross, joins):
    if cross is None or any(cost is None for cost in joins):
        return None
    diffs = [Fraction(cost) - Fraction(cross) for cost in joins]
    return int(min(diffs) < -Fraction(1, 20) and max(diffs) > Fraction(1, 20))

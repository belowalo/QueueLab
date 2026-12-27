"""Bounded, collector-clock orchestration for the three frozen pilot tapes."""

from bisect import bisect_left
from collections import Counter, deque
from fractions import Fraction
from itertools import tee

from queuelab import book, replay

SECOND = 1_000_000
DAY = 86_400 * SECOND
FEATURE_STEP = 100_000
FEATURE_LOOKBACK = 127 * FEATURE_STEP
MATERIALITY = Fraction(1, 20)
SCENARIOS = {
    "base": (0, "prints_first"),
    "minus_100ms": (-100_000, "prints_first"),
    "plus_100ms": (100_000, "prints_first"),
    "opposite_ties": (0, "depth_first"),
}


class Window:
    """One lookahead record plus a bounded slice of an ordered stream."""

    def __init__(self, records):
        self.records = iter(records)
        self.pending = next(self.records, None)
        self.items = deque()
        self.peak = 0

    def through(self, lower, upper):
        while self.items and self.items[0]["local_us"] < lower:
            self.items.popleft()
        while self.pending is not None and self.pending["local_us"] <= upper:
            if self.pending["local_us"] >= lower:
                self.items.append(self.pending)
            self.pending = next(self.records, None)
        self.peak = max(self.peak, len(self.items))
        return list(self.items)


def feature_reason(decision, books, times, trade_start):
    """Check exactly 128 past-only depth samples, ending at decision time."""
    t = decision["t_us"]
    start = t - FEATURE_LOOKBACK
    if trade_start is None or trade_start > start:
        return "feature_trade_start"
    for sample in range(start, t + 1, FEATURE_STEP):
        index = bisect_left(times, sample) - 1
        if index < 0:
            return "feature_no_book"
        depth = books[index]
        if not depth["valid"] or depth["epoch"] != decision["epoch"]:
            return "feature_invalid_book"
        if sample - depth["local_us"] > 2 * SECOND:
            return "feature_stale_depth"
        if len(depth["bids"]) != 10 or len(depth["asks"]) != 10:
            return "feature_top_ten"
    return ""


def key(row):
    return tuple(row[field] for field in ("symbol", "day", "t_us", "side"))


def assemble(decision, outcomes):
    """Return exact paired deltas, reversal and the common censor reason."""
    pairs = {(row["rule"], row["action"]): row for row in outcomes}
    expected = {(rule, action) for rule in replay.RULES for action in ("cross", "join")}
    if len(outcomes) != 6 or pairs.keys() != expected or any(key(row) != key(decision) for row in outcomes):
        raise ValueError("unpaired replay rows")
    reasons = {row["censor_reason"] for row in outcomes}
    if len(reasons) != 1:
        raise ValueError("asymmetric censoring")
    reason, = reasons
    if reason:
        if any(row["cost_bp"] is not None for row in outcomes):
            raise ValueError("censored replay has a cost")
        return None, None, reason
    readiness = {row["label_ready_us"] for row in outcomes}
    if (any(row["cost_bp"] is None for row in outcomes) or len(readiness) != 1
            or None in readiness or next(iter(readiness)) <= decision["t_us"]):
        raise ValueError("incomplete paired costs or maturity")
    cross = {pairs[rule, "cross"]["cost_bp"] for rule in replay.RULES}
    if len(cross) != 1:
        raise ValueError("inconsistent crossing cost")
    cross_cost, = cross
    deltas = {rule: pairs[rule, "join"]["cost_bp"] - cross_cost for rule in replay.RULES}
    return deltas, min(deltas.values()) < -MATERIALITY < MATERIALITY < max(deltas.values()), ""


def run_tape(changes, trades, symbol, day, midnight, horizon, spacing, trace_budget=10, trade_end=None):
    """Consume one tape. Only a short clock window and per-key summaries persist."""
    input_counts = Counter()
    book_counts = Counter()
    state = book.BookState()

    def count_changes():
        for change in changes:
            input_counts["changes"] += 1
            yield change

    def count_books():
        for depth in book.iter_books(count_changes(), state=state):
            book_counts["batches"] += 1
            if not depth["valid"]:
                book_counts["invalid:" + depth["reason"]] += 1
            yield depth

    trade_start = None
    last_trade = None

    def count_trades():
        nonlocal trade_start, last_trade
        for trade in trades:
            if last_trade is not None and trade["local_us"] < last_trade:
                raise ValueError("trade receipt inversion")
            last_trade = trade["local_us"]
            if trade_start is None:
                trade_start = last_trade
            input_counts["trades"] += 1
            yield trade

    decision_books, window_books = tee(count_books())
    scan = Window(window_books)
    prints = Window(count_trades())
    hourly = [Counter() for _ in range(24)]
    stats = {name: Counter() for name in SCENARIOS}
    positives = {name: set() for name in SCENARIOS}
    complete = {name: set() for name in SCENARIOS}
    fills = {name: {rule: Counter() for rule in replay.RULES} for name in SCENARIOS}
    spread_sum = {name: 0.0 for name in SCENARIOS}
    traces = []

    for decision in book.decisions(decision_books, symbol, day, spacing_s=spacing):
        t = decision["t_us"]
        waterfall = hourly[(t - midnight) // (3600 * SECOND)]
        waterfall["scheduled"] += 1
        if decision["side"] == "buy":
            # Continuous gaps are at most two seconds. Allow worst-case
            # arrival, cancellation and markout rounding, plus print padding.
            stop = min(midnight + DAY - 1, t + (horizon + 8) * SECOND)
            depths = scan.through(t - FEATURE_LOOKBACK - 2 * SECOND, stop)
            times = [depth["local_us"] for depth in depths]
            trade_window = prints.through(t - 2 * SECOND - FEATURE_STEP, stop + FEATURE_STEP)
        if not decision["eligible"]:
            waterfall["book_excluded:" + decision["reason"]] += 1
            continue
        waterfall["book_eligible"] += 1
        if trade_end is not None and trade_end < t:
            reason = "feature_trade_end"
        else:
            reason = feature_reason(decision, depths, times, trade_start)
        if reason:
            waterfall[reason] += 1
            continue
        waterfall["feature_eligible"] += 1
        start_index = bisect_left(times, t) - 1
        if depths[start_index]["batch"] != decision["batch"]:
            raise ValueError("replay window lost strict as-of book")
        replay_books = depths[start_index:]
        for name, (shift, ties) in SCENARIOS.items():
            outcomes = replay.evaluate(decision, replay_books, trade_window, shift_us=shift,
                                       ties=ties, horizon_s=horizon)
            deltas, reversal, reason = assemble(decision, outcomes)
            bucket = stats[name]
            bucket["attempted"] += 1
            if reason:
                bucket["censored:" + reason] += 1
                if name == "base":
                    waterfall["censored:" + reason] += 1
                if all(row["fill_qty"] + row["sweep_qty"] == decision["size"] for row in outcomes):
                    bucket["markout_only"] += 1
                    if name == "base":
                        waterfall["markout_only"] += 1
                continue
            bucket["complete"] += 1
            decision_key = key(decision)
            complete[name].add(decision_key)
            spread_sum[name] += float(max(deltas.values()) - min(deltas.values()))
            for row in outcomes:
                if row["action"] == "join":
                    quantities = fills[name][row["rule"]]
                    fill = row["fill_qty"]
                    quantities["full" if fill == decision["size"] else "partial" if fill else "no_fill"] += 1
                    if row["sweep_qty"]:
                        quantities["sweep"] += 1
                        if any(step["event"] == "sweep" and step["reason"] != "missed_join"
                               for step in row["trace"]):
                            quantities["forced_sweep"] += 1
            if reversal:
                positives[name].add(decision_key)
                if name == "base" and len(traces) < trace_budget:
                    traces.append(dict(key=decision_key, deltas=deltas, outcomes=outcomes))
            if name == "base":
                waterfall["complete"] += 1
                waterfall["D_positive"] += int(reversal)

    # Release the trailing decision cursor before consuming the archive tails.
    del decision_books
    deque(scan.records, maxlen=0)
    deque(prints.records, maxlen=0)
    if trade_end is not None and last_trade != trade_end:
        raise ValueError("trade end differs from signed input metadata")
    base = positives["base"]
    scenarios = {}
    for name in SCENARIOS:
        bucket = stats[name]
        scenarios[name] = dict(bucket, D_positive=len(positives[name]),
                               retained=len(base & positives[name]),
                               missing_base_positives=len(base - complete[name]),
                               fills=fills[name],
                               mean_absolute_rule_spread_bp=(spread_sum[name] / bucket["complete"]
                                                             if bucket["complete"] else None))
    return dict(symbol=symbol, day=day, inputs=input_counts, books=dict(book_counts, epochs=state.epoch,
                unknown_deletes=state.unknown_deletes),
                hourly=hourly, scenarios=scenarios, traces=traces,
                peak_window=dict(books=scan.peak, trades=prints.peak))


def audit_tape(books, trades):
    """Independent whole-tape streaming reconciliation and conservation."""
    volume = Counter(dict.fromkeys(("T", "M", "U", "unmatched", "total", "input_qty"), 0))
    excluded = {}

    def count_trades():
        for trade in trades:
            volume["input_qty"] += trade["qty"]
            yield trade

    for row in replay.reconcile_intervals(books, count_trades()):
        touched = sum(touch["T"] for touch in row["touches"])
        volume.update(T=touched, M=sum(touch["M"] for touch in row["touches"]),
                      U=sum(touch["U"] for touch in row["touches"]),
                      unmatched=row["unmatched_qty"], total=row["total_trade_qty"])
        if row["reason"]:
            counts = excluded.setdefault(row["reason"], Counter())
            counts.update(T=touched, unmatched=row["unmatched_qty"], total=row["total_trade_qty"])
    if not volume["input_qty"] == volume["total"] == volume["T"] + volume["unmatched"]:
        raise ValueError("whole-tape print volume was not assigned exactly once")
    if volume["T"] != volume["M"] + volume["U"]:
        raise ValueError("whole-tape reconciliation does not conserve at-touch quantity")
    return dict(volume=volume, excluded_volume=excluded)


def assess(tapes):
    """Exact signed week-one tests. No float participates in a gate."""
    scheduled = sum(h["scheduled"] for tape in tapes for h in tape["hourly"])
    complete = sum(tape["scenarios"]["base"].get("complete", 0) for tape in tapes)
    positives = sum(tape["scenarios"]["base"]["D_positive"] for tape in tapes)
    matched = sum(tape["volume"]["M"] for tape in tapes)
    touched = sum(tape["volume"]["T"] for tape in tapes)
    tape_ratios = [ratio(tape["volume"]["M"], tape["volume"]["T"]) for tape in tapes]
    pooled = ratio(matched, touched)
    equal_tape = sum(tape_ratios) / len(tapes) if all(r is not None for r in tape_ratios) else None
    symbols = {}
    for symbol in sorted({tape["symbol"] for tape in tapes}):
        group = [tape["volume"] for tape in tapes if tape["symbol"] == symbol]
        m, t = (sum(v[field] for v in group) for field in ("M", "T"))
        symbols[symbol] = dict(M=m, T=t, ratio=ratio(m, t))
    values = [v["ratio"] for v in symbols.values()]
    equal_symbol = sum(values) / len(values) if all(r is not None for r in values) else None
    retained = {name: sum(tape["scenarios"][name]["retained"] for tape in tapes) for name in SCENARIOS}
    retention = {name: ratio(count, positives) for name, count in retained.items()}
    survival = ratio(complete, scheduled)
    ambiguous = (None in (pooled, equal_tape, equal_symbol) or
                 len({r >= Fraction(95, 100) for r in (pooled, equal_tape, equal_symbol)}) != 1)
    gates = dict(survival=None if survival is None else survival >= Fraction(7, 10),
                 reconciliation=None if ambiguous else pooled >= Fraction(95, 100),
                 support=positives >= 200 and all(t["scenarios"]["base"]["D_positive"] >= 30 for t in tapes),
                 **{name: None if retention[name] is None else retention[name] >= Fraction(6, 10)
                    for name in ("minus_100ms", "plus_100ms")})
    if gates["survival"] is None or gates["reconciliation"] is None:
        disposition = "BLOCKED"
    elif positives == 0 or any(gates[name] is False for name in gates if name != "support"):
        disposition = "SWITCH"
    elif not gates["support"]:
        disposition = "SUPPORT_ONLY"
    else:
        disposition = "PASS"
    return dict(disposition=disposition, gates=gates, scheduled=scheduled, complete=complete,
                survival=survival, D_positive=positives, M=matched, T=touched, pooled=pooled,
                equal_tape=equal_tape, equal_symbol=equal_symbol, per_symbol=symbols,
                per_tape=tape_ratios, retained=retained, retention=retention)


def ratio(numerator, denominator):
    return Fraction(numerator, denominator) if denominator else None

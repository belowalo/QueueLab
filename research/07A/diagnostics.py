"""Six-session WSELOB-2017 order reconstruction diagnostics.

Adam Marszałek (2023), Mendeley Data V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Local read-only input. Reconstructs order states, checks reported aggregates,
and writes derived diagnostics. No order identifiers or quantities are exported.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "private/runs/07"
OUTPUT = ROOT / "private/runs/07A/audit.json"
DAYS = ("20170102", "20170103", "20170104", "20170105", "20170109", "20170110")
SOURCE = "Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1, CC BY 4.0"
EXPECTED = {
    "PEKAO_lob_2017_zlib.h5": "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6",
    "PEKAO_trades_2017_zlib.h5": "7101a929f1882842f857e1467faf56b192c7f0df763027995b06a3fb7b9f1d53",
}
SECOND = 10**9
LOCAL = timezone(timedelta(hours=1))


class Row(NamedTuple):
    index: int
    time: int
    priority: int
    date: int
    symbol: int
    price: int
    total: int
    quantity: int
    order: int
    count: int
    side: int
    kind: bytes
    action: bytes
    decimals: int

    @property
    def identity(self):
        return self.symbol, self.date, self.order

    @property
    def level(self):
        return (2 if self.side == 5 else self.side), self.price, self.decimals

    @property
    def reported(self):
        return self.total, self.count


class Position(NamedTuple):
    level: tuple
    quantity: int
    opened_ns: int | None


def next_position(row, old, age_start_ns):
    if row.action == b'D':
        return None
    opened_now = row.time if row.time >= age_start_ns else None
    if row.action == b'M':
        opened = old.opened_ns if old else None
        if old is not None and (old.level != row.level or row.quantity > old.quantity):
            opened = opened_now
        return Position(row.level, row.quantity, opened)
    if row.action == b'A':
        return Position(row.level, row.quantity, opened_now)
    if row.action == b'Y':
        return Position(row.level, row.quantity, None)
    raise ValueError(f"unexpected action {row.action!r}")


class Book:
    """Materialize per-level orders and rescan quantities for each check."""

    def __init__(self, age_start_ns):
        self.age_start_ns = age_start_ns
        self.active = {}
        self.levels = defaultdict(dict)

    def pair(self, level):
        orders = self.levels.get(level, {})
        return sum(orders.values()), len(orders)

    def apply(self, row):
        key = row.identity
        old = self.active.pop(key, None)
        if old is not None:
            del self.levels[old.level][key]
        new = next_position(row, old, self.age_start_ns)
        if new is not None:
            self.active[key] = new
            self.levels[new.level][key] = new.quantity
        return old


def peg_destination(delete, add):
    """Observed fingerprint. Caller must already have both adjacent rows."""
    if (
        delete.kind == add.kind == b'P'
        and delete.action == b'D'
        and add.action == b'A'
        and delete.identity == add.identity
        and delete.level[0] == add.level[0]
        and delete.decimals == add.decimals
        and delete.level != add.level
        and delete.quantity == add.quantity > 0
        and add.time - delete.time in (0, 1000)
        and delete.reported == (add.total - add.quantity, add.count - 1)
    ):
        return add.level
    return None


def components(rows, before, destinations):
    """Connect rows sharing an order, old level, new level or report level."""
    pending = []
    for row in rows:
        touched = {row.identity + (True,), row.level}
        old = before.get(row.identity)
        if old is not None:
            touched.add(old.level)
        if row.index in destinations:
            touched.add(destinations[row.index])
        merged = [row]
        separate = []
        for keys, group in pending:
            if keys & touched:
                touched.update(keys)
                merged.extend(group)
            else:
                separate.append((keys, group))
        separate.append((touched, merged))
        pending = separate
    return [sorted(group, key=lambda row: row.index) for _, group in pending]


def solve_order(rows, before, before_pairs, expected, destinations, age_start_ns=0):
    """Find all distinct feasible terminal states, with bounded search.

    Outside identities are fixed. Every step must satisfy the lifecycle and
    the reported volume/count at the report's level. Return a first witness
    and whether all feasible terminal states match the archive replay.
    """
    active = dict(before)
    totals = dict(before_pairs)
    witness = None
    divergent = False
    if len(rows) > 16:
        return "limit", None
    explored = set()
    expected = {key: value for key, value in expected.items() if value is not None}

    def shift(position, direction):
        if position is not None:
            volume, count = totals[position.level]
            totals[position.level] = (volume + direction * position.quantity, count + direction)

    def search(remaining, order):
        nonlocal witness, divergent
        state = remaining, tuple(sorted(active.items()))
        if state in explored:
            return
        explored.add(state)
        if len(explored) > 25000:
            raise OverflowError
        if not remaining:
            if witness is None:
                witness = order
            divergent |= active != expected
            return
        for i in remaining:
            row = rows[i]
            key = row.identity
            old = active.get(key)
            if (old is None) != (row.action in (b'A', b'Y')):
                continue
            if row.action == b'D' and old.level != row.level:
                continue
            new = next_position(row, old, age_start_ns)
            shift(old, -1)
            shift(new, 1)
            if new is None:
                active.pop(key)
            else:
                active[key] = new
            if totals[destinations.get(row.index, row.level)] == row.reported:
                search(tuple(j for j in remaining if i != j), order + (row.index,))
            if old is None:
                active.pop(key)
            else:
                active[key] = old
            shift(new, -1)
            shift(old, 1)

    try:
        search(tuple(range(len(rows))), ())
    except OverflowError:
        return "limit", None
    if witness is None:
        return "infeasible", None
    return ("divergent" if divergent else "equivalent"), witness


def grid(day):
    start = datetime.strptime(day, "%Y%m%d").replace(tzinfo=LOCAL, hour=10)
    first = int(start.timestamp()) * SECOND
    return [first + i * 30 * SECOND for i in range(601)]


def local_time(timestamp):
    instant = datetime.fromtimestamp(timestamp // SECOND, LOCAL)
    return instant.strftime("%H:%M:%S") + f".{timestamp % SECOND:09}"


def report_grid(times, invalid_intervals, snapshots):
    invalid = [
        time for time in times
        if any(start < time and (end is None or time <= end)
               for start, end in invalid_intervals)
    ]
    invalid_set = set(invalid)
    return {
        "snapshot_utc_ns": invalid,
        "start_utc_ns": [
            t for t, end in zip(times, times[1:]) if t in invalid_set or end in invalid_set
        ],
        "matched_best_level_snapshot_utc_ns": [
            time for time in invalid if snapshots[time]
        ],
    }


def audit(rows, day, trades=()):
    times = grid(day)
    cutoffs = iter(times)
    cutoff = next(cutoffs, None)
    age_start_ns = times[0] - 3600 * SECOND
    book = Book(age_start_ns)
    status = Counter()
    variants = {name: Counter() for name in ("pre_row", "final_group", "separate_sides", "drop_type_P", "drop_nonpositive")}
    variant_active = {name: {} for name in ("separate_sides", "drop_type_P", "drop_nonpositive")}
    variant_levels = {name: defaultdict(dict) for name in variant_active}
    unresolved = {}
    resolved_intervals = []
    raw_unresolved = {}
    raw_intervals = []
    witnesses = []
    error_windows = []
    bad_rows = Counter()
    action_counts = Counter()
    reset_times = []
    seed_times = []
    grid_best_tainted = {}
    max_interevent_gap = 0
    crossed = empty = 0
    previous_timestamp = previous_index = None
    report_deltas = Counter()
    peg_pairs = {}
    for first, second in zip(rows, rows[1:]):
        if peg_destination(first, second) is not None:
            peg_pairs[first.index] = second
    row_positions = {row.index: i for i, row in enumerate(rows)}

    def close(opened, intervals, level, time):
        if level in opened:
            intervals.append((opened.pop(level), time, level))

    for time, iterator in groupby(rows, key=lambda row: row.time):
        group = list(iterator)
        while cutoff is not None and cutoff <= time:
            bids = [level for level, orders in book.levels.items() if level[0] == 1 and level[1] > 0 and orders]
            asks = [level for level, orders in book.levels.items() if level[0] == 2 and level[1] > 0 and orders]
            best = [max(bids, key=lambda level: level[1])] if bids else []
            if asks:
                best.append(min(asks, key=lambda level: level[1]))
            crossed += bool(bids and asks and best[0][1] >= best[1][1])
            empty += not bids or not asks
            grid_best_tainted[cutoff] = tuple(best)
            cutoff = next(cutoffs, None)
        if previous_timestamp is not None:
            status["clock_inversions"] += time < previous_timestamp
            if times[0] <= time <= times[-1]:
                max_interevent_gap = max(max_interevent_gap, time - previous_timestamp)
        previous_timestamp = time
        status["groups"] += 1
        status["tied_groups"] += len(group) > 1
        status["max_group_rows"] = max(status["max_group_rows"], len(group))
        if any(row.action == b'F' for row in group):
            if len(group) != 1:
                raise ValueError("reset in a mixed group requires separate epoch handling")
            status["events"] += 1
            action_counts["F"] += 1
            reset_times.append(time)
            for level in tuple(unresolved):
                close(unresolved, resolved_intervals, level, time)
            for level in tuple(raw_unresolved):
                close(raw_unresolved, raw_intervals, level, time)
            book = Book(age_start_ns)
            for active in variant_active.values():
                active.clear()
            for levels in variant_levels.values():
                levels.clear()
            previous_index = group[0].index
            continue
        before = {row.identity: book.active[row.identity] for row in group if row.identity in book.active}
        destinations = {
            row.index: peg_pairs[row.index].level for row in group
            if row.index in peg_pairs and peg_pairs[row.index].time == time
        }
        levels = {row.level for row in group} | {p.level for p in before.values()} | set(destinations.values())
        before_pairs = {level: book.pair(level) for level in levels}
        checked = {}
        trace = defaultdict(list)
        for row in group:
            status["events"] += 1
            status["checked"] += 1
            action_counts[row.action.decode()] += 1
            status["index_nonconsecutive"] += previous_index is not None and row.index != previous_index + 1
            previous_index = row.index
            status["time_in_grid_window"] += times[0] <= time < times[-1]
            status["nonpositive_price"] += row.price <= 0
            status["nonpositive_qty"] += row.quantity <= 0
            status["short_sell_rows"] += row.side == 5
            if row.action == b'Y':
                seed_times.append(time)
            pre = book.pair(row.level)
            old = book.apply(row)
            status["duplicate_add"] += old is not None and row.action == b'A'
            status["unknown_reference"] += old is None and row.action in (b'D', b'M')
            status["delete_level_differs"] += row.action == b'D' and old is not None and old.level != row.level
            if row.action == b'D' and old is not None:
                status["delete_qty_differs"] += old.quantity != row.quantity
            status["modify_moves_level"] += row.action == b'M' and old is not None and old.level != row.level
            after = book.pair(row.level)
            checked[row.index] = after
            trace[row.level].append((row.index, after))
            if old is not None and old.level != row.level:
                trace[old.level].append((row.index, book.pair(old.level)))
            if pre == row.reported:
                status["pre_matches"] += 1
            for metric, replay, reference in zip(("volume", "count"), pre, row.reported):
                variants["pre_row"][metric] += replay != reference
            for name, active in variant_active.items():
                level_book = variant_levels[name]
                previous = active.pop(row.identity, None)
                if previous is not None:
                    del level_book[previous][row.identity]
                level = (row.side, row.price, row.decimals) if name == "separate_sides" else row.level
                excluded = name == "drop_type_P" and row.kind == b'P' or name == "drop_nonpositive" and row.price <= 0
                if not excluded and row.action != b'D':
                    active[row.identity] = level
                    level_book[level][row.identity] = row.quantity
                candidate = level_book[level]
                variants[name]["volume"] += sum(candidate.values()) != row.total
                variants[name]["count"] += len(candidate) != row.count
            if after == row.reported:
                close(raw_unresolved, raw_intervals, row.level, time)
            else:
                raw_unresolved.setdefault(row.level, time)
        for row in group:
            final = book.pair(row.level)
            variants["final_group"]["volume"] += final[0] != row.total
            variants["final_group"]["count"] += final[1] != row.count
        broken = [row for row in group if checked[row.index] != row.reported]
        broken_ids = {row.index for row in broken}
        for row in broken:
            current = checked[row.index]
            status["volume_errors"] += current[0] != row.total
            status["count_errors"] += current[1] != row.count
            status["either_errors"] += 1
            status["both_errors"] += current[0] != row.total and current[1] != row.count
            status["tied_errors"] += len(group) > 1
            status["same_level_tied_errors"] += len(trace[row.level]) > 1
            status["at_group_start"] += before_pairs[row.level] == row.reported
            status["at_group_end"] += book.pair(row.level) == row.reported
            status["other_prefix_matches"] += any(j != row.index and p == row.reported for j, p in trace[row.level])
            sign_v = (row.total > current[0]) - (row.total < current[0])
            sign_n = (row.count > current[1]) - (row.count < current[1])
            report_deltas[f"{sign_v},{sign_n}"] += 1
            bad_rows[f"{row.action.decode()}/{row.kind.decode()}/{row.side}"] += 1
        if broken:
            error_windows.append(time)
        for component in components(group, before, destinations) if broken else ():
            bad = [row for row in component if row.index in broken_ids]
            if not bad:
                continue
            identities = {row.identity for row in component}
            start_orders = {key: before[key] for key in identities if key in before}
            end_orders = {key: book.active.get(key) for key in identities}
            known_pairs = {
                row.index: destinations[row.index]
                for row in component
                if row.index in destinations
                and before_pairs[destinations[row.index]] == row.reported
            }
            result, order = solve_order(
                component, start_orders, before_pairs, end_orders, known_pairs, age_start_ns
            )
            status[f"component_{result}"] += 1
            status[f"errors_{result}"] += len(bad)
            witnesses.append({
                "t_ns": time, "archive_index": [r.index for r in component],
                "mismatch_index": [r.index for r in bad], "result": result,
                "witness": order,
            })
            if result == "equivalent":
                broken_ids.difference_update(r.index for r in bad)
        # A prior invalid level is cleared only by a later trustworthy same-level
        # report, or by a fully observed adjacent pegged move's corroboration.
        for row in group:
            i = row_positions[row.index]
            if i > 0:
                prior = rows[i - 1]
                if prior.index in peg_pairs and prior.time < time and row.index not in broken_ids:
                    if (
                        unresolved.get(prior.level) == prior.time
                        and before_pairs[row.level] == prior.reported
                        and checked[row.index] == row.reported
                    ):
                        close(unresolved, resolved_intervals, prior.level, time)
                        status["cross_time_pegs_confirmed"] += 1
            if row.index in broken_ids:
                unresolved.setdefault(row.level, time)
            elif row.index not in destinations:
                close(unresolved, resolved_intervals, row.level, time)
    if cutoff is not None:
        raise ValueError("session ended before last requested cutoff")

    def intervals_and_grid(closed, opened):
        intervals = closed + [(since, None, level) for level, since in opened.items()]
        intervals.sort(key=lambda entry: (entry[0], entry[2]))
        best_tainted = {
            time: any(level in best and start < time and (end is None or time <= end)
                      for start, end, level in intervals)
            for time, best in grid_best_tainted.items()
        }
        return {
            "intervals": intervals,
            "positive_duration": sum(end is None or end > start for start, end, _ in intervals),
            "max_duration_ns": max((end - start for start, end, _ in intervals if end is not None), default=0),
            "grid": report_grid(times, [(a, b) for a, b, _ in intervals], best_tainted),
        }

    trade_flags = Counter()
    trade_window_ns = []
    for row in trades:
        if times[0] <= row[1] < times[-1]:
            trade_window_ns.append(row[1])
            trade_flags[f"{row[7].decode()}/{row[8].decode()}"] += 1
    return {
        "counts": dict(status), "variants": variants, "mismatch_actions_types_sides": bad_rows,
        "mismatch_report_minus_book_signs": report_deltas, "action_counts": action_counts,
        "reset_t_ns": reset_times, "seed_rows": len(seed_times),
        "last_seed_t_ns": max(seed_times, default=None),
        "peg_pairs": len(peg_pairs),
        "tied_peg_pairs": sum(rows[row_positions[index]].time == add.time for index, add in peg_pairs.items()),
        "mismatch_group_count": len(error_windows),
        "mismatch_local_extrema": [local_time(t) for t in (min(error_windows), max(error_windows))] if error_windows else [],
        "mismatch_groups_in_grid_window": sum(times[0] <= t < times[-1] for t in error_windows),
        "raw_policy": intervals_and_grid(raw_intervals, raw_unresolved),
        "validated_policy": intervals_and_grid(resolved_intervals, unresolved),
        "witnesses": witnesses,
        "phase": {
            "explicit_market_phase": False, "both_sides_missing_or_one_sided_grid": empty,
            "locked_or_crossed_grid": crossed, "max_order_gap_ns_in_window": max_interevent_gap,
            "trade_flags_in_window": trade_flags,
            "max_trade_gap_ns_in_window": max((b - a for a, b in zip(trade_window_ns, trade_window_ns[1:])), default=None),
        },
    }


def main():
    sys.path.insert(0, str(DATA / "deps"))
    import h5py

    for name, expected in EXPECTED.items():
        with (DATA / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"input digest mismatch for {name}")
    order_file, trade_file = (DATA / name for name in EXPECTED)
    result = {
        "source": SOURCE, "sha256": EXPECTED,
        "transformation": "Read-only independent reconstruction, aggregate reconciliation and strict-prefix grid audit.",
        "days": {},
    }
    with h5py.File(order_file, "r") as orders, h5py.File(trade_file, "r") as trades:
        for day in DAYS:
            rows = [Row(*row) for row in orders[f"d{day}"]["table"][:].tolist()]
            day_result = audit(rows, day, trades[f"d{day}"]["table"][:].tolist())
            result["days"][day] = day_result
            print(day, day_result["counts"], flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Independent grid comparison using only the most recent WSE-reported level totals.

Adam Marszałek (2023), WSELOB-2017, V1 https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Derived checks: bucket positive prices by side, sample before each 30 s grid point.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from warsaw_schema import ROOT, h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))


def levels(rows, grid):
    """Treat aggregate messages as observations. No order ID or queue logic."""
    index = 0
    bids, asks = {}, {}
    for cutoff in grid:
        while index < len(rows) and rows[index][1] < cutoff:
            _, _, _, _, _, px, total, _, _, count, side, _, action, scale = rows[index]
            index += 1
            if action == b'F':
                bids.clear()
                asks.clear()
            elif px > 0:
                assert side in (1, 2, 5) and 0 <= scale <= 4
                book = bids if side == 1 else asks
                price = px * 10 ** (4 - scale)
                if total > 0:
                    book[price] = (total, count)
                else:
                    book.pop(price, None)
        yield bids.copy(), asks.copy()


def check(name, rows, compare):
    # January Warsaw 10:00–15:00 is UTC 09:00–14:00.
    start = datetime.strptime(name, 'd%Y%m%d').replace(tzinfo=timezone.utc, hour=9)
    grid = [int(start.timestamp()) * 10**9 + i * 30_000_000_000 for i in range(601)]
    reported = list(levels(rows, grid))
    stats = Counter()
    for before, after in zip(reported, reported[1:]):
        for side, best in enumerate((max, min)):
            if not before[side]:
                stats['empty'] += 1
                continue
            price = best(before[side])
            size = before[side][price][0]
            end_size = after[side].get(price, (0, 0))[0]
            stats['raw_depth_loss' if 2*end_size <= size else 'raw_other'] += 1
    if compare:
        from queuelab.warsaw_book import snapshots
        for snap, t, books in zip(snapshots(name[1:], grid), grid, reported, strict=True):
            assert snap['t_ns'] == t
            if not snap['valid']:
                stats['invalid'] += 1
                continue
            assert snap['last_event_ns'] < t
            for label, expected, reverse in zip(('bids','asks'), books, (True,False)):
                actual = {p:(sum(q for q,_ in queue),len(queue)) for p,queue in snap[label].items()}
                prices = sorted(expected, reverse=reverse)[:5]
                if prices != sorted(actual, reverse=reverse)[:5] or any(actual[p] != expected[p] for p in prices):
                    stats['top5_mismatch'] += 1
                if actual != expected:
                    stats['any_level_mismatch'] += 1
                stats['valid_sides'] += 1
    return stats


if __name__ == '__main__':
    total = Counter()
    with h5py.File(ROOT/'PEKAO_lob_2017_zlib.h5', 'r') as file:
        for name in sorted(file)[:6]:
            result = check(name, file[name]['table'][:].tolist(), '--compare' in sys.argv)
            print(name, dict(result))
            total.update(result)
    print('total', dict(total))

"""Development only. Independently sum displayed size and compare with WSELOB."""
from collections import Counter
from warsaw_schema import ROOT, h5py

def audit(rows):
    stats = Counter()
    orders = {}
    sums = Counter()
    counts = Counter()
    last = 0
    for row in rows:
        _, time, priority, date, symbol, price, total, qty, oid, number, side, kind, action, scale = row
        stats['events'] += 1
        if time < last:
            stats['clock_inversions'] += 1
        last = time
        if action == b'F':
            orders.clear()
            sums.clear()
            counts.clear()
            continue
        key = (symbol, date, oid)
        # Both short sells (5) and ordinary sells (2) contribute to ask depth.
        level = (2 if side == 5 else side, price, scale)
        if key in orders:
            old, old_qty = orders.pop(key)
            sums[old] -= old_qty
            counts[old] -= 1
            if action == b'A':
                stats['duplicate_add'] += 1
        elif action in (b'M', b'D'):
            stats['unknown_reference'] += 1
        if action in (b'A', b'M', b'Y'):
            orders[key] = (level, qty)
            sums[level] += qty
            counts[level] += 1
        elif action != b'D':
            raise ValueError(action)
        stats['checked'] += 1
        if sums[level] != total:
            stats['size_errors'] += 1
        if counts[level] != number:
            stats['count_errors'] += 1
    return stats

if __name__ == '__main__':
    overall = Counter()
    with h5py.File(ROOT/'PEKAO_lob_2017_zlib.h5', 'r') as f:
        for day in sorted(f)[:6]:
            result = audit(f[day]['table'][:].tolist())
            print(day, result)
            overall.update(result)
    print('Total', overall)

"""Independently check 07A witnesses and shared 07B snapshot output.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Transforms the six read-only session prefixes into verification
counts and hashes. Uses direct scans of a flat active-order map.
"""
from hashlib import sha256
from itertools import groupby
import json
import sys

from diagnostics import DATA, DAYS, OUTPUT, SECOND, grid


def key(row):
    return row[4], row[3], row[8]


def level(row):
    return (2 if row[10] == 5 else row[10]), row[5], row[13]


def pair(state, target):
    quantities = [order[1] for order in state.values() if order[0] == target]
    return sum(quantities), len(quantities)


def apply(state, row, opening):
    action = row[12]
    if action == b'F':
        state.clear()
        return
    position = state.pop(key(row), None)
    quote = level(row)
    quantity = row[7]
    assert quantity > 0
    if action in (b'A', b'Y'):
        assert position is None
        age = row[1] if action == b'A' and row[1] >= opening else None
    else:
        assert position is not None
        if action == b'D':
            assert position[0] == quote
            return
        assert action == b'M'
        age = position[2]
        if quantity > position[1] or quote != position[0]:
            age = row[1] if row[1] >= opening else None
    state[key(row)] = quote, quantity, age


def display(state):
    sides = {1: {}, 2: {}}
    for (side, price, decimals), quantity, age in state.values():
        assert decimals == 2
        if price > 0:
            sides[side].setdefault(price * 100, []).append((quantity, age))
    return [
        {price: tuple(sorted(items, key=lambda item: (item[0], item[1] or -1)))
         for price, items in sides[side].items()}
        for side in (1, 2)
    ]


def check(rows, evidence, shared, times):
    opening = times[0] - 3600 * SECOND
    by_time = {}
    for component in evidence["witnesses"]:
        by_time.setdefault(component["t_ns"], []).append(component)
    raw = {}
    corrected = {}
    last = None
    epoch = 0
    requests = iter(zip(times, shared, strict=True))
    request = next(requests, None)
    invalid_ns = []
    prefix_hash = sha256()
    verified = 0
    split_peg = None
    pending = None
    for timestamp, records in groupby(rows, lambda row: row[1]):
        group = list(records)
        while request is not None and request[0] <= timestamp:
            time, snapshot = request
            assert snapshot["last_event_ns"] == last
            assert snapshot["epoch"] == epoch
            assert snapshot["t_ns"] == time
            book = display(raw)
            assert [snapshot["bids"], snapshot["asks"]] == book
            if not snapshot["valid"]:
                invalid_ns.append(time)
            prefix_hash.update(json.dumps([time, epoch, last, book], sort_keys=True).encode())
            request = next(requests, None)
        last = timestamp
        if pending is not None:
            add = group[0]
            assert add[11:13] == (b'P', b'A')
            assert key(add) == key(pending) and level(add) != level(pending)
            assert add[1] - pending[1] == 1000
            assert pair(corrected, level(add)) == (pending[6], pending[9])
            assert (add[6], add[9]) == (pending[6] + add[7], pending[9] + 1)
            verified += 1
            split_peg = [pending[1], add[1]]
            pending = None
        by_index = {row[0]: row for row in group}
        sequence = list(by_index)
        overrides = {}
        for component in by_time.get(timestamp, []):
            if component["witness"] is None:
                assert pending is None and len(group) == 1
                pending = group[0]
                assert pending[11:13] == (b'P', b'D')
                continue
            original = component["archive_index"]
            positions = [sequence.index(i) for i in original]
            for position, index in zip(positions, component["witness"], strict=True):
                sequence[position] = index
            for index in original:
                row = by_index[index]
                if row[11:13] == (b'P', b'D'):
                    add = by_index[index + 1]
                    assert add[11:13] == (b'P', b'A')
                    assert key(add) == key(row) and level(add) != level(row)
                    overrides[index] = level(add)
        for row in group:
            apply(raw, row, opening)
            epoch += row[12] == b'F'
        for index in sequence:
            row = by_index[index]
            apply(corrected, row, opening)
            if row[12] != b'F' and row is not pending:
                assert pair(corrected, overrides.get(index, level(row))) == (row[6], row[9]), index
                verified += 1
        assert raw == corrected, timestamp
    assert request is None and pending is None
    assert verified == evidence["counts"]["checked"]
    return {
        "verified_rows": verified, "archive_equals_witness_at_every_group_end": True,
        "shared_state_grid_sha256": prefix_hash.hexdigest(),
        "shared_invalid_grid_utc_ns": invalid_ns, "split_peg_utc_ns": split_peg,
    }


def main():
    from queuelab.warsaw_book import snapshots
    import queuelab.warsaw_book as adapter

    sys.path.insert(0, str(DATA / "deps"))
    import h5py

    evidence = json.loads(OUTPUT.read_text(encoding="utf-8"))
    result = {
        "source": evidence["source"],
        "transformation": "Independent full active-map reconciliation and 07B snapshot comparison.",
        "adapter_sha256": sha256(open(adapter.__file__, "rb").read()).hexdigest(),
        "days": {},
    }
    with h5py.File(DATA / "PEKAO_lob_2017_zlib.h5", "r") as orders:
        for day in DAYS:
            times = grid(day)
            result["days"][day] = check(
                orders[f"d{day}"]["table"][:].tolist(), evidence["days"][day],
                snapshots(day, times), times,
            )
            print(day, result["days"][day], flush=True)
    OUTPUT.with_name("crosscheck.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

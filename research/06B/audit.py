"""Audit native BTC-USD order lifecycles and visible same-price priority."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from uuid import UUID

from cache import DAYS, RUN, atomic_json

ZERO = Decimal(0)
HORIZON = timedelta(seconds=5)


def quantity(event, key):
    value = event.get(key)
    return Decimal(value) if value is not None else None


def book_rows(snapshot):
    for side, key in [('buy', 'bids'), ('sell', 'asks')]:
        for price, size, oid in snapshot[key]:
            yield oid, (side, Decimal(price)), Decimal(size)


def audit(events, day):
    snapshots = [e for e in events if e['type'] == 'full_snapshot']
    if len(snapshots) != 1:
        raise ValueError('This audit requires one initial snapshot')
    snapshot, = snapshots
    cutoff = snapshot['sequence']
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    stop = start + timedelta(minutes=3)
    counts, inventory, amendments = Counter(), Counter(), Counter()
    positions, balances, queues = {}, {}, defaultdict(dict)
    pending, closed, opened, hits, first_amendment = {}, {}, {}, {}, {}
    history, priority_issues, issues = defaultdict(list), [], []
    matches, sequences, validated_ids = set(), {}, set()
    cases = {}
    previous_sequence = cutoff
    previous_time = first = latest = None

    def check_id(oid):
        if oid not in validated_ids:
            if str(UUID(oid)) != oid:
                counts['noncanonical_uuid'] += 1
            validated_ids.add(oid)

    def add(oid, level, amount):
        balances[oid], positions[oid] = amount, level
        queues[level][oid] = None

    def move(oid, level):
        queues[positions[oid]].pop(oid)
        positions[oid] = level
        queues[level][oid] = None

    def flag(name, event, oid):
        counts[name] += 1
        issues.append(dict(check=name, sequence=event['sequence'], order_id=oid))

    for oid, level, amount in book_rows(snapshot):
        check_id(oid)
        if oid in balances or amount <= 0:
            raise ValueError('Invalid initial snapshot inventory')
        history[oid].append(dict(type='full_snapshot', sequence=cutoff,
                                 side=level[0], price=level[1], size=amount))
        add(oid, level, amount)
        inventory['snapshot'] += amount
    counts['initial'] = len(balances)
    snapshot_seen = False
    for e in events:
        kind, seq = e['type'], e['sequence']
        if kind == 'full_snapshot':
            snapshot_seen = True
            continue
        if seq in sequences:
            counts['duplicate_exact' if sequences[seq] == e else 'duplicate_conflict'] += 1
            continue
        sequences[seq] = e
        if seq <= cutoff:
            counts['snapshot_covered'] += 1
            continue
        counts['applicable_before_snapshot_line'] += not snapshot_seen
        if seq != previous_sequence + 1:
            counts['forward_gap_events' if seq > previous_sequence else 'sequence_regressions'] += 1
            counts['skipped_sequence_numbers'] += max(0, seq - previous_sequence - 1)
        previous_sequence = seq
        time = datetime.fromisoformat(e['time'])
        if time.utcoffset() != timedelta(0) or e['product_id'] != 'BTC-USD':
            raise ValueError('Unexpected timezone or product')
        first = time if first is None else min(first, time)
        latest = time if latest is None else max(latest, time)
        counts['exchange_time_before_start'] += time < start
        counts['exchange_time_at_or_after_end'] += time >= stop
        counts['exchange_time_regressions'] += previous_time is not None and time < previous_time
        counts['exchange_time_ties'] += previous_time == time
        previous_time = time
        counts[kind] += 1
        if kind == 'match':
            maker, taker = e['maker_order_id'], e['taker_order_id']
            size, trade = quantity(e, 'size'), e['trade_id']
            if trade in matches:
                flag('duplicate_trade_id', e, maker)
            matches.add(trade)
            if size <= 0 or maker == taker:
                flag('invalid_match', e, maker)
            for oid, role in [(maker, 'maker'), (taker, 'taker')]:
                check_id(oid)
                history[oid].append(dict(e, role=role))
                if oid in closed:
                    flag('event_after_done', e, oid)
            if maker not in balances:
                flag('unknown_maker', e, maker)
            else:
                level = (e['side'], quantity(e, 'price'))
                if positions[maker] != level:
                    flag('maker_level_disagrees', e, maker)
                else:
                    first_positive = next((oid for oid in queues[level] if balances[oid] > 0), None)
                    if first_positive != maker:
                        counts['visible_queue_head_disagrees'] += 1
                        priority_issues.append(dict(sequence=seq, maker=maker, head=first_positive))
                balances[maker] -= size
                inventory['maker'] += size
                if balances[maker] < 0:
                    flag('negative_maker_balance', e, maker)
                hits.setdefault(maker, (time, seq))
            if taker in balances:
                # An observed role switch debits the extant balance. Its trigger may be absent.
                balances[taker] -= size
                inventory['resting_taker'] += size
                counts['resting_taker_match'] += 1
                if balances[taker] < 0:
                    flag('negative_taker_balance', e, taker)
            elif pending.get(taker) is not None:
                pending[taker] -= size
                if pending[taker] < 0:
                    flag('negative_pending_taker_balance', e, taker)
            elif taker not in pending:
                flag('taker_not_received_or_resting', e, taker)
            continue

        oid = e['order_id']
        check_id(oid)
        history[oid].append(e)
        if oid in closed:
            flag('event_after_done', e, oid)
        if kind == 'received':
            if oid in pending or oid in balances:
                flag('received_existing_id', e, oid)
            pending[oid] = quantity(e, 'size')
        elif kind == 'open':
            size = quantity(e, 'remaining_size')
            amount = pending.pop(oid, None)
            if oid in balances:
                raise ValueError('Duplicate resting order ID')
            if amount is not None:
                counts['received_to_open_checked'] += 1
                if size != amount:
                    flag('received_to_open_disagrees', e, oid)
            else:
                flag('open_without_sized_receive', e, oid)
            add(oid, (e['side'], quantity(e, 'price')), size)
            opened[oid] = (time, seq)
            inventory['open'] += size
        elif kind == 'change':
            old, new = quantity(e, 'old_size'), quantity(e, 'new_size')
            reason = e.get('reason', 'unspecified')
            amendments[reason] += 1
            if oid not in balances:
                counts['nonresting_change'] += 1
                if pending.get(oid) is not None and new is not None:
                    if pending[oid] != old:
                        flag('pending_change_old_size_disagrees', e, oid)
                    pending[oid] = new
                continue
            counts['resting_change'] += 1
            first_amendment.setdefault(oid, (time, seq))
            if balances[oid] != old:
                flag('resting_change_old_size_disagrees', e, oid)
            side, price = positions[oid]
            old_price = quantity(e, 'old_price')
            new_price = quantity(e, 'new_price')
            if old_price is None:
                old_price = quantity(e, 'price')
            if e['side'] != side or (old_price is not None and old_price != price):
                flag('resting_change_old_level_disagrees', e, oid)
            new_level = (side, new_price if new_price is not None else price)
            if new_level != positions[oid]:
                counts['resting_reprice'] += 1
            if new > old:
                counts['resting_size_increase'] += 1
            if new_level != positions[oid] or new > old:
                move(oid, new_level)
                counts['priority_reset'] += 1
            elif new < old:
                counts['priority_retained_size_down'] += 1
            inventory['amendment_delta'] += new - balances[oid]
            balances[oid] = new
        elif kind == 'done':
            observed = quantity(e, 'remaining_size')
            closed[oid] = (time, seq, e['reason'])
            if oid not in balances:
                expected = pending.pop(oid, None)
                if expected is not None and observed is not None:
                    counts['nonresting_done_checked'] += 1
                    if expected != observed:
                        flag('nonresting_done_disagrees', e, oid)
                continue
            expected = balances.pop(oid)
            level = positions.pop(oid)
            queues[level].pop(oid)
            if (e['side'], quantity(e, 'price')) != level:
                flag('resting_done_level_disagrees', e, oid)
            inventory['done_reported'] += observed
            inventory['done_residual'] += expected - observed
            counts['resting_closures_checked'] += 1
            if expected != observed:
                cases[oid] = dict(expected=expected, reported=observed, history=history[oid])
                counts['resting_done_disagrees'] += 1
        else:
            raise ValueError(f'Unexpected native event type {kind}')

    inventory['ending'] = sum(balances.values(), ZERO)
    net = (inventory['snapshot'] + inventory['open'] + inventory['amendment_delta']
           - inventory['maker'] - inventory['resting_taker'] - inventory['done_reported'])
    if net - inventory['ending'] != inventory['done_residual']:
        raise ValueError('Global inventory roll-forward failed')

    # Match the original fixed follow-up rule using the final recorded timestamp.
    # Exclude all six original cases for comparable results.
    suspect_ids = set(cases)
    for oid, events_for_order in history.items():
        entered = next((e['sequence'] for e in events_for_order
                        if e['type'] in ('open', 'full_snapshot')), None)
        if entered is not None and any(e.get('role') == 'taker' and e['sequence'] > entered
                                      for e in events_for_order):
            suspect_ids.add(oid)
    cohort = Counter()
    for oid, (time, seq) in opened.items():
        match = hits.get(oid)
        closure = closed.get(oid)
        amendment = first_amendment.get(oid)
        # Mark equal-time events by sequence, with an inclusive exact 5 s endpoint.
        hit = bool(match and seq < match[1] and time <= match[0] <= time + HORIZON)
        close = bool(closure and seq < closure[1] and time <= closure[0] <= time + HORIZON)
        if match and match[0] < time:
            cohort['first_maker_before_open_timestamp'] += 1
        cohort['exact_5s_maker'] += bool(hit and match[0] == time + HORIZON)
        if time < start or time >= stop:
            cohort['open_outside_exchange_window'] += 1
        if time + HORIZON > previous_time:
            cohort['right_censored'] += 1
            continue
        cohort['eligible_before_exclusion'] += 1
        if oid in suspect_ids:
            cohort['suspect_eligible'] += 1
            cohort['suspect_with_maker'] += hit
            continue
        cohort['eligible'] += 1
        cohort['any_maker'] += hit
        cohort['same_timestamp_maker'] += bool(hit and match[0] == time)
        amended = bool(amendment and seq < amendment[1] and time <= amendment[0] <= time + HORIZON)
        cohort['amended_within_5s'] += amended
        cohort['maker_within_5s_after_amendment'] += bool(amended and hit and amendment[1] < match[1])
        if close:
            cohort['done_' + closure[2]] += 1

    return dict(counts=counts, cohort=cohort, amendments=amendments, inventory=inventory,
                first_exchange_time=first, max_exchange_time=latest, final_exchange_time=previous_time,
                issues=issues, visible_priority_issues=priority_issues, unresolved=cases,
                role_switch_histories={oid: history[oid] for oid in suspect_ids - set(cases)})


def main():
    for day in DAYS:
        path = RUN / f'{day}.jsonl.gz'
        manifest = json.loads((RUN / f'{day}.manifest.json').read_bytes())
        compressed = path.read_bytes()
        native = gzip.decompress(compressed)
        if (sha256(compressed).hexdigest() != manifest['gzip_sha256']
                or sha256(native).hexdigest() != manifest['jsonl_sha256']):
            raise ValueError(f'Cache digest mismatch for {day}')
        events = list(map(json.loads, native.splitlines()))
        if len(events) != sum(row['events'] for row in manifest['slices']):
            raise ValueError(f'Cache event count mismatch for {day}')
        result = audit(events, day)
        atomic_json(RUN / f'{day}.audit.json', result)
        print(day, dict(result['counts']), dict(result['cohort']), flush=True)


if __name__ == '__main__':
    main()

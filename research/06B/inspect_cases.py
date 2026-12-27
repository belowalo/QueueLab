"""Reproduce the maker-only ledger and trace every original mismatch privately."""
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
import gzip
import json

from cache import DAYS, RUN, atomic_json


def referenced_ids(event):
    if event['type'] == 'match':
        return (event['maker_order_id'], event['taker_order_id'])
    oid = event.get('order_id')
    return (oid,) if oid is not None else ()


def extract(events):
    active = {}
    histories = defaultdict(list)
    snapshot = next(e for e in events if e['type'] == 'full_snapshot')
    cutoff = snapshot['sequence']
    for side, key in [('buy', 'bids'), ('sell', 'asks')]:
        for price, qty, oid in snapshot[key]:
            active[oid] = Decimal(qty)
            histories[oid].append(dict(type='full_snapshot', sequence=cutoff,
                                       price=price, size=qty, side=side))
    cases = []
    for e in events:
        kind = e['type']
        if kind == 'full_snapshot' or e['sequence'] <= cutoff:
            continue
        if kind == 'match':
            maker, taker = referenced_ids(e)
            histories[maker].append(dict(e, role='maker'))
            histories[taker].append(dict(e, role='taker'))
            active[maker] -= Decimal(e['size'])
            continue
        oid = e['order_id']
        histories[oid].append(e)
        if kind == 'open':
            active[oid] = Decimal(e['remaining_size'])
        elif kind == 'change' and oid in active:
            active[oid] = Decimal(e['new_size'])
        elif kind == 'done' and oid in active:
            expected = active.pop(oid)
            if expected != Decimal(e['remaining_size']):
                cases.append(dict(order_id=oid, expected=expected, reported=e['remaining_size']))
    for case in cases:
        oid = case['order_id']
        history = histories[oid]
        balance_entry = next(e for e in history if e['type'] in ('open', 'full_snapshot'))
        last_terms = next(e for e in reversed(history) if e['type'] in
                          ('open', 'full_snapshot', 'change'))
        last_match = next(e for e in reversed(history) if e['type'] == 'match')
        done = history[-1]
        last_price = Decimal(last_terms.get('new_price', last_terms.get('price')))
        pre_entry_taker = sum((Decimal(e['size']) for e in history
                               if e.get('role') == 'taker'
                               and e['sequence'] < balance_entry['sequence']), Decimal(0))
        post_entry_taker = sum((Decimal(e['size']) for e in history
                                if e.get('role') == 'taker'
                                and e['sequence'] > balance_entry['sequence']), Decimal(0))
        case.update(
            history=history,
            snapshot_covered_history=[e for e in events if e['sequence'] <= cutoff
                                      and oid in referenced_ids(e)],
            post_entry_taker=post_entry_taker,
            pre_entry_taker=pre_entry_taker,
            remaining_after_both_roles=case['expected'] - post_entry_taker,
            final_price_minus_last_observed_limit=Decimal(done['price']) - last_price,
            final_done_minus_match_seconds=(datetime.fromisoformat(done['time']) -
                                            datetime.fromisoformat(last_match['time'])).total_seconds(),
            events_between_last_match_and_done=[
                e for e in events if last_match['sequence'] < e['sequence'] < done['sequence']],
        )
    return cases


if __name__ == '__main__':
    for day in DAYS:
        with gzip.open(RUN / f'{day}.jsonl.gz', 'rt') as stream:
            cases = extract(list(map(json.loads, stream)))
        independent = json.loads((RUN / f'{day}.audit.json').read_bytes())
        residuals = {row['order_id'] for row in cases
                     if row['remaining_after_both_roles'] != Decimal(row['reported'])}
        switches = {row['order_id'] for row in cases if row['post_entry_taker']}
        if residuals != independent['unresolved'].keys():
            raise AssertionError('Disagreement between the two inventory ledgers')
        if switches != independent['role_switch_histories'].keys():
            raise AssertionError('Disagreement between the two role-switch checks')
        atomic_json(RUN / f'{day}.cases.json', cases)
        print(day, f'{len(cases)} original, {len(switches)} role switches, {len(residuals)} residual')

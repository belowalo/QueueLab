"""Synthetic native full feed fixtures."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research' / '06B'))
from audit import audit
from inspect_cases import extract

DAY = '2024-01-01'
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
A, B, C, D = (str(UUID(int=i)) for i in range(1, 5))


def event(kind, seq, at, **fields):
    return dict(type=kind, sequence=seq, product_id='BTC-USD',
                time=(START + timedelta(seconds=at)).isoformat(), **fields)


def snapshot(*rows):
    return dict(type='full_snapshot', sequence=10, bids=[], asks=list(rows))


def received(oid, seq, at, qty, side='sell', price='100'):
    return event('received', seq, at, order_id=oid, size=qty, side=side,
                 price=price, order_type='limit')


def opened(oid, seq, at, qty, side='sell', price='100'):
    return event('open', seq, at, order_id=oid, remaining_size=qty, side=side, price=price)


def trade(maker, taker, seq, at, qty, price='100'):
    return event('match', seq, at, trade_id=seq, maker_order_id=maker,
                 taker_order_id=taker, size=qty, side='sell', price=price)


def done(oid, seq, at, qty='0', side='sell', price='100', reason='filled'):
    return event('done', seq, at, order_id=oid, remaining_size=qty,
                 side=side, price=price, reason=reason)


def change(oid, seq, at, old, new, old_price='100', new_price='100'):
    return event('change', seq, at, order_id=oid, side='sell', old_size=old,
                 new_size=new, old_price=old_price, new_price=new_price, reason='modify_order')


class LifecycleTest(unittest.TestCase):
    def test_case_with_pre_and_post_open_taker_and_delayed_snapshot(self):
        data = [received(A, 9, 0, '3'), received(B, 11, 0, '5', 'buy'),
                trade(A, B, 12, 0, '3'), snapshot(['100', '3', A], ['101', '2', C]),
                done(A, 13, 0), opened(B, 14, 0, '2', 'buy', '99'),
                trade(C, B, 15, 1, '2', '101'), done(B, 16, 1, side='buy', price='101'),
                done(C, 17, 1, price='101'), received(D, 18, 8, '1')]
        result = audit(data, DAY)
        self.assertEqual(result['counts']['applicable_before_snapshot_line'], 2)
        self.assertEqual(result['counts']['snapshot_covered'], 1)
        self.assertEqual(result['counts']['received_to_open_checked'], 1)
        self.assertEqual(result['counts']['resting_taker_match'], 1)
        self.assertEqual(result['counts']['resting_done_level_disagrees'], 1)
        self.assertEqual(result['inventory']['done_residual'], 0)
        self.assertEqual(result['cohort']['suspect_eligible'], 1)
        case, = extract(data)
        self.assertEqual(case['pre_entry_taker'], Decimal(3))
        self.assertEqual(case['post_entry_taker'], Decimal(2))
        self.assertEqual(case['remaining_after_both_roles'], Decimal(0))

    def test_maker_residual_stays_unresolved(self):
        data = [snapshot(['100', '3', A]), received(B, 11, 1, '2', 'buy'),
                trade(A, B, 12, 1, '2'), done(B, 13, 1, side='buy'), done(A, 14, 2)]
        result = audit(data, DAY)
        self.assertEqual(result['unresolved'][A]['expected'], Decimal(1))
        self.assertEqual(result['inventory']['done_residual'], Decimal(1))
        self.assertEqual(result['counts']['skipped_sequence_numbers'], 0)

    def test_size_down_retains_visible_priority(self):
        result = audit([snapshot(['100', '2', A], ['100', '3', B]), change(A, 11, 1, '2', '1'),
                        received(C, 12, 2, '1', 'buy'), trade(A, C, 13, 2, '1')], DAY)
        self.assertEqual(result['counts']['priority_retained_size_down'], 1)
        self.assertEqual(result['counts']['visible_queue_head_disagrees'], 0)

    def test_reprice_and_size_up_reset_priority(self):
        data = [snapshot(['100', '2', A], ['100', '3', B], ['101', '3', C]),
                change(A, 11, 1, '2', '3'), change(B, 12, 2, '3', '3', new_price='101'),
                received(D, 13, 3, '1', 'buy'), trade(B, D, 14, 3, '1', '101')]
        result = audit(data, DAY)
        self.assertEqual(result['counts']['priority_reset'], 2)
        self.assertEqual(result['counts']['resting_reprice'], 1)
        issue, = result['visible_priority_issues']
        self.assertEqual((issue['head'], issue['maker']), (C, B))

    def test_duplicates_gap_and_order_id_reuse(self):
        first = received(A, 11, 0, '1')
        result = audit([snapshot(), first, first, dict(first, size='2'),
                        opened(A, 13, 0, '1'), done(A, 14, 1, '1', reason='canceled'),
                        received(A, 15, 2, '1')], DAY)
        self.assertEqual(result['counts']['duplicate_exact'], 1)
        self.assertEqual(result['counts']['duplicate_conflict'], 1)
        self.assertEqual(result['counts']['skipped_sequence_numbers'], 1)
        self.assertEqual(result['counts']['event_after_done'], 1)

    def test_exact_horizon_and_tied_exchange_time(self):
        data = [snapshot(), received(A, 11, 1, '2'), opened(A, 12, 1, '2'),
                received(B, 13, 1, '1'), opened(B, 14, 1, '1'),
                received(C, 15, 1, '1', 'buy'), trade(A, C, 16, 1, '1'),
                received(D, 17, 6, '2', 'buy'), trade(A, D, 18, 6, '1'),
                trade(B, D, 19, 6, '1')]
        result = audit(data, DAY)
        self.assertEqual(result['cohort']['eligible'], 2)
        self.assertEqual(result['cohort']['any_maker'], 2)
        self.assertEqual(result['cohort']['exact_5s_maker'], 1)
        self.assertEqual(result['cohort']['same_timestamp_maker'], 1)

    def test_right_edge_receipt_window_and_censor(self):
        data = [snapshot(), received(A, 11, 176, '1'), opened(A, 12, 176, '1'),
                received(B, 13, 180, '1'), opened(B, 14, 180, '1')]
        result = audit(data, DAY)
        self.assertEqual(result['counts']['exchange_time_at_or_after_end'], 2)
        self.assertEqual(result['cohort']['open_outside_exchange_window'], 1)
        self.assertEqual(result['cohort']['right_censored'], 2)


if __name__ == '__main__':
    unittest.main()

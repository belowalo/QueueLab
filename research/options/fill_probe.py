"""Exploratory development-only prefix diagnostics, isolated from the frozen pilot."""
from pathlib import Path
from datetime import datetime, timezone
from itertools import takewhile
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'src'))
from queuelab import ingest, pilot, replay

original = replay.evaluate

def sample(symbol, day):
    start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 10**6
    end = start + 3600 * 10**6
    def events(feed, read):
        path = root / 'private/raw/pilot' / feed / day / (symbol + '.csv.gz')
        return takewhile(lambda r: r['local_us'] < end + 12_000_000, read(path))

    rows = []
    def observe(d, books, trades, **kwargs):
        outcomes = original(d, books, trades, **kwargs)
        if d['t_us'] >= end or kwargs['shift_us'] or kwargs['ties'] != 'prints_first':
            return outcomes
        delta, _, reason = pilot.assemble(d, outcomes)
        if reason:
            return outcomes
        buy = d['side'] == 'buy'
        bid, ask = books[0]['bids'][0], books[0]['asks'][0]
        assert books[0]['local_us'] < d['t_us']
        own, opp = (bid,ask) if buy else (ask,bid)
        join = {r['rule']:r for r in outcomes if r['action']=='join'}
        cross = next(r for r in outcomes if r['action']=='cross')
        gain = float(abs(cross['vwap']-own[0])*20000/d['mid2'])
        full = [r['fill_qty']==d['size'] for r in join.values()]
        rows.append([np.log(own[1]/1e8),np.log(opp[1]/1e8),
                     (ask[0]-bid[0])*20000/d['mid2'],int(buy),
                     int(any(full) and not all(full)),int(join['proportional']['fill_qty']==d['size']),
                     int(max(delta.values())>0 and min(delta.values())<0),
                     int(max(delta.values())>0 and gain>0.05)])
        return outcomes

    with patch.object(replay,'evaluate',observe):
        pilot.run_tape(events('incremental_book_L2',ingest.iter_changes),
                       events('trades',ingest.iter_trades),symbol,day,start,5,10)
    arr=np.array(rows)
    print(symbol,day,len(arr),arr[:,4:].sum(axis=0),flush=True)
    return arr

if __name__=='__main__':
    train=sample('BTCUSDT','2024-01-01')
    test=sample('BTCUSDT','2024-02-01')
    eth=sample('ETHUSDT','2024-01-01')
    for target in [4,5]:
        model=LogisticRegression().fit(train[:,:4],train[:,target])
        for x in [test,eth]:
            y=x[:,target]
            p=model.predict_proba(x[:,:4])[:,1]
            print(target,len(y),roc_auc_score(y,p),brier_score_loss(y,p),
                  brier_score_loss(y,np.full(len(y),train[:,target].mean())))

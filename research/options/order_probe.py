"""Measure recorded order support from public Coinbase minute slices. No raw output."""
import collections, json, requests
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from datetime import datetime
from decimal import Decimal

def fetch(day,minute):
    channels=['full_snapshot','open','match','done','change','received']
    filters=[dict(channel=c,symbols=['BTC-USD']) for c in channels]
    response=requests.get('https://api.tardis.dev/v1/data-feeds/coinbase',
        params={'from':day+'T00:00:00.000Z','offset':minute,'filters':json.dumps(filters)},timeout=45)
    response.raise_for_status()
    for line in response.content.splitlines():
        if line.strip():
            yield json.loads(line.split(b' ',1)[1])

def audit(day):
    messages=[m for minute in range(3) for m in fetch(day,minute)]
    snapshot=next(m for m in messages if m['type']=='full_snapshot')
    active={oid:Decimal(q) for k in ('asks','bids') for p,q,oid in snapshot[k]}
    levels={oid:(s,Decimal(p)) for k,s in [('asks','sell'),('bids','buy')] for p,q,oid in snapshot[k]}
    size=collections.Counter()
    depth=collections.Counter(levels.values())
    for oid,qty in active.items():
        size[levels[oid]]+=qty
    features={}
    counts=collections.Counter(initial=len(active))
    seq=snapshot['sequence']
    starts={}
    hits={}
    suspect=set()
    takers=collections.Counter()
    ends={}
    for event in messages:
        if event['sequence']<=snapshot['sequence']:
            continue
        kind=event['type']
        assert kind!='full_snapshot'
        assert event['sequence']==seq+1,(seq,event['sequence'])
        seq+=1
        t=datetime.fromisoformat(event['time']).timestamp()
        counts[kind]+=1
        oid=event.get('order_id')
        if kind=='open':
            assert oid not in active
            level=(event['side'],Decimal(event['price']))
            levels[oid]=level
            features[oid]=[np.log1p(float(size[level])*1000),np.log1p(float(event['remaining_size'])*1000),
                           int(event['side']=='buy'),np.log1p(depth[level])]
            active[oid]=Decimal(event['remaining_size'])
            size[level]+=active[oid]
            depth[level]+=1
            starts[oid]=t
        elif kind=='match':
            takers[event['taker_order_id']]+=Decimal(event['size'])
            maker=event['maker_order_id']
            assert maker in active
            active[maker]-=Decimal(event['size'])
            size[levels[maker]]-=Decimal(event['size'])
            assert active[maker]>=0
            hits.setdefault(maker,t)
        elif kind=='change' and oid in active:
            assert active[oid]==Decimal(event['old_size'])
            if 'price' in event and Decimal(event['price'])!=levels[oid][1]:
                counts['price_change']+=1
                size[levels[oid]]-=active[oid]
                depth[levels[oid]]-=1
                levels[oid]=(event['side'],Decimal(event['price']))
                depth[levels[oid]]+=1
                size[levels[oid]]+=active[oid]
            size[levels[oid]]+=Decimal(event['new_size'])-active[oid]
            active[oid]=Decimal(event['new_size'])
        elif kind=='done' and oid in active:
            remaining=active.pop(oid)
            size[levels[oid]]-=remaining
            depth[levels[oid]]-=1
            if remaining!=Decimal(event['remaining_size']):
                counts['remaining_mismatch']+=1
                suspect.add(oid)
                if takers[oid]==remaining-Decimal(event['remaining_size']):
                    counts['explained_by_taker']+=1
                if counts['remaining_mismatch']<=2:
                    print('remaining mismatch',remaining,event['remaining_size'],event['reason'],oid in starts,flush=True)
            ends[oid]=(t,event['reason'])
    rows=[]
    for oid,start in starts.items():
        if oid in suspect:
            continue
        if start+5>t:
            continue
        counts['eligible']+=1
        rows.append(features[oid]+[int(hits.get(oid,float('inf'))<=start+5)])
        if hits.get(oid,float('inf'))<=start+5:
            counts['any_fill']+=1
        if oid in ends and ends[oid][0]<=start+5:
            counts['done_'+ends[oid][1]]+=1
    print(day,dict(counts),flush=True)
    return np.asarray(rows)

if __name__=='__main__':
    train,feb,mar=[audit(day) for day in ['2024-01-01','2024-02-01','2024-03-01']]
    for width in [3,4]:
        model=LogisticRegression().fit(train[:,:width],train[:,-1])
        for test in (feb,mar):
            y=test[:,-1]
            p=model.predict_proba(test[:,:width])[:,1]
            print('features, base rate, AP, Brier, constant Brier',width,y.mean(),
                  average_precision_score(y,p),brier_score_loss(y,p),
                  brier_score_loss(y,np.full(len(y),train[:,-1].mean())))

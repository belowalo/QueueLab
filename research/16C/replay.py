"""Generated-only Warsaw Study 3 replay, no market files or calendar downloads."""
from pathlib import Path
import sys
from itertools import islice
from time import perf_counter, process_time
from collections import Counter
from math import isclose

ROOT = Path(__file__).resolve().parents[2]
for name in ("15C","15B","10B"):
    sys.path.insert(0,str(ROOT/"research"/name))
import group
from group import (Stream, Forecast, COUNT, FULL, RATE, IMBAL, PLAIN, VIEWS, SEEDS, ARMS,
                   defaultdict, fsum, replace, fixture_design, fit_ladder, fitting_block, subsets,
                   adapter, membership_hash, SharedJoin, json)
import bridge
from bridge import Message, Replay, STEP, T, DAY, audit, feature_values
from scenarios import Scenario, MS, midnight_ns
from fixtures import Partition, Features, Outcome, ROLES
from ladder import COUNT_FIELDS, EXTRA_FIELDS
from queuelab.warsaw_targets import label_values
from threadpoolctl import threadpool_limits, threadpool_info

GRID = {f"delay_{v}ms":Scenario("fixed",v) for v in (0,10,100,500,1000)}
GRID.update({f"batch_{w}ms_phase_{p}":Scenario("batch",w,p)
             for w in (10,100,500,1000) for p in (0,w//2)})
assert list(GRID)==VIEWS
MIDNIGHT = midnight_ns(DAY.isoformat())


def tape(slot, starts):
    """One independent 15B synthetic session on a normalized local clock."""
    events = list(bridge.generated()[:11])
    for i in range(-2,starts+1):
        for offset in (-1000,-750,-500,-300,-100,-50,-10,-5,0):
            for side, oid, price in ((1,1,10000),(2,11,10002)):
                q = 3 + ((slot*19 + i*17 + side*11 + offset*3 + i*i*side) % 35)
                events.append(Message(T+i*STEP+offset*MS,b"M",oid,side,price,q,q,1))
    stamp = T+starts*STEP
    while stamp < T+600*STEP:
        stamp += 4*STEP
        events.append(Message(stamp,b"M",5,1,9996,14,14,1))
    # A gap in phase eligibility just before the first clean flow prefix.
    off = ((T-STEP-90*MS,T-STEP-60*MS),) if slot==92 else ()
    return Replay(events,off_phase=off,phase_known=True)


def cutoffs(t, scenario):
    c = scenario.cutoff(t,MIDNIGHT)
    prior = scenario.cutoff(t-STEP,MIDNIGHT)
    if c-prior != STEP or not 0 <= t-c <= 1000*MS:
        raise ValueError("Illegal flow prefix")
    return c,prior


def inputs(replay, key, t, scenario):
    c, prior = cutoffs(t,scenario)
    current, old = replay.before(c), replay.before(prior)
    if current is None or old is None:
        return None, "missing_prefix", None
    if not current["valid"] or not old["valid"] or current["epoch"]!=old["epoch"]:
        return None, "invalid_or_reset", None
    if not current["bids"] or not current["asks"]:
        return None, "empty_side", None
    if current["last_event_ns"]>=c or old["last_event_ns"]>=prior:
        raise ValueError("Strict cutoff violated")
    values = feature_values(current,old)
    count = (int(key.side=="ask"),*(values[name] for name in COUNT_FIELDS[1:]))
    return Features(key,count,tuple(values[name] for name in EXTRA_FIELDS)),None,t-current["last_event_ns"]


def build(d):
    parts, ledgers = {}, {name:{} for name in GRID}
    stats = {name:Counter() for name in GRID}
    messages = 0
    for role in ROLES:
        rows, outcomes = [], []
        schedule = d.roster(role)
        for pos in range(0,len(schedule),2*d.starts):
            keys = schedule[pos:pos+2*d.starts]
            slot = d.slots.index(keys[0].session)+1
            replay = tape(slot,d.starts)
            messages += len(replay.times)
            origin = keys[0].t_ns
            # The 15B book lives on its fictional day. Map by local elapsed time.
            if origin-midnight_ns(keys[0].session)!=T-MIDNIGHT:
                raise ValueError("Session origin mismatch")
            clean = {}
            for key in keys:
                t = T+key.t_ns-origin
                target = label_values(replay.before(t),replay.before(t+STEP),key.side)
                outcomes.append(Outcome(key,target["depth_loss"],bool(target["better_quote_at_end"]),target["unknown_reason"]))
                feature,reason,_ = inputs(replay,key,t,GRID["delay_0ms"])
                if reason:
                    raise ValueError("Unexpected clean fixture failure")
                rows.append(feature)
                clean[key] = feature
            if role!="holdout":
                continue
            by_lag = {}
            for name,case in GRID.items():
                lag = T-case.cutoff(T,MIDNIGHT)
                if lag not in by_lag:
                    by_lag[lag] = {(row["t_ns"],row["side"]):row for row in
                                   islice(audit.ledger(replay.fixture,lag_ns=lag,strict_phase=True),len(keys))}
                for key, label in zip(keys,outcomes[-len(keys):],strict=True):
                    t = T+key.t_ns-origin
                    audit_row = by_lag[lag][t,key.side]
                    if audit_row["clean_reasons"] or audit_row["loss"]!=label.depth_loss or audit_row["better"]!=label.better_quote:
                        raise ValueError("Clean ledger disagreement")
                    row, issue, age = inputs(replay,key,t,case)
                    reason = issue or ",".join(audit_row["input_reasons"]) or None
                    if name=="delay_0ms" and (row!=clean[key] or reason):
                        raise ValueError("Zero-lag input mismatch")
                    if age is not None:
                        stats[name]["max_source_age_ns"] = max(stats[name]["max_source_age_ns"],age)
                    stats[name]["lag_ns"] = lag
                    if reason:
                        stats[name]["excluded_"+reason] += 1
                        ledgers[name][key] = reason
                    else:
                        ledgers[name][key] = row
                        stats[name]["available"] += 1
                        stats[name]["changed"] += int(row.count!=clean[key].count)
        parts[role] = Partition(role,tuple(rows),tuple(outcomes))
    return parts,ledgers,stats,messages


def degraded(model,ledger,view):
    rows = [row for row in ledger.values() if not isinstance(row,str)]
    stream = replace(COUNT,scenario=view)
    outputs = {r.key:r for r in model.predict(rows,scenario=view) if r.stream==stream}
    if outputs.keys()!=ledger.keys():
        raise ValueError("Scenario keys changed")
    return [replace(outputs[key],probability=None,unavailable_reason=value) if isinstance(value,str)
            else outputs[key] for key,value in ledger.items()]


def generate():
    d = fixture_design(12)
    parts,ledgers,stats,messages = build(d)
    train,tune,cal = [parts[k] for k in ("train","tune","calibrate")]
    model = fit_ladder(d,train,tune,cal)
    keys = tuple(row.key for row in fitting_block(d,train,"train")[0].outcomes)
    cal_rows = fitting_block(d,cal,"calibrate")[0].outcomes
    groups = defaultdict(list)
    for row in cal_rows:
        groups[row.key.session].append(row.depth_loss)
    rate = fsum(sum(v)/len(v) for v in groups.values())/len(groups)
    features = parts["holdout"].features
    streams = defaultdict(list)
    for row in model.predict(features):
        streams[row.stream].append(row)
    streams[RATE] = [replace(r,stream=RATE,probability=rate if r.probability is not None else None)
                     for r in streams[COUNT]]
    from sklearn.linear_model import LogisticRegression
    from draft_models import date_weights, logistic as make_logit, fit_intercept, make_predictions
    from ladder import COUNT_FIELDS
    def plain(rows):
        return [[v for col,v in zip(COUNT_FIELDS,row.count,strict=True) if not col.endswith("_count")] for row in rows]
    tr, train_x, _ = fitting_block(d,train,"train")
    cf, cal_x, _ = fitting_block(d,cal,"calibrate")
    base = make_logit(model.logistic.selected_c)
    base.fit(plain(train_x),[r.depth_loss for r in tr.outcomes],
             logisticregression__sample_weight=date_weights([r.key for r in train_x]))
    offset = fit_intercept(cf,make_predictions([r.key for r in cf.outcomes],base.predict_proba(plain(cal_x))[:,1]))
    detail = dict(zip((r.key for r in features),offset.transform(base.predict_proba(plain(features))[:,1]),strict=True))
    streams[PLAIN] = [Forecast(r.key,PLAIN,detail.get(r.key),r.unavailable_reason) for r in streams[COUNT]]
    def matrix(rows):
        return [[row.count[COUNT_FIELDS.index("imbalance_l1")],row.count[0]] for row in rows]
    fold, rows, _ = fitting_block(d,train,"train")
    logistic = LogisticRegression(C=1,penalty="l1",solver="liblinear",random_state=17)
    logistic.fit(matrix(rows),[r.depth_loss for r in fold.outcomes],sample_weight=date_weights([r.key for r in rows]))
    probs = dict(zip((r.key for r in features),logistic.predict_proba(matrix(features))[:,1],strict=True))
    streams[IMBAL] = [Forecast(r.key,IMBAL,probs.get(r.key),r.unavailable_reason) for r in streams[COUNT]]
    for view in VIEWS:
        streams[view] = degraded(model,ledgers[view],view)
    arms, members = [], {}
    for seed in SEEDS:
        for name in ARMS:
            stream = Stream(name,"clean","raw")
            subset = subsets(keys,seed)
            members[seed,name] = subset
            forecasts = tuple(Forecast(k,stream,.25+(j*seed%13)/100+(.02 if name==ARMS[1] else 0))
                              for j,k in enumerate(d.roster("holdout")))
            arms.append(adapter.Arm(seed,stream,membership_hash(subset[5]),forecasts))
    return SharedJoin(d,keys,lambda:parts["holdout"].outcomes),dict(streams),tuple(arms),members,stats,messages


if __name__ == "__main__":
    wall, cpu = perf_counter(), process_time()
    with threadpool_limits(limits=1):
        join, streams, arms, members, stats, messages = generate()
        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise ValueError("Thread limit")
        result = join.run(streams,arms,members)
    result.update(replay_stats=stats,timestamp_groups=messages)
    path = ROOT/"private/runs/16C/varied.json"
    content = json.dumps(result,sort_keys=True,allow_nan=False)
    if path.exists():
        if path.read_text(encoding="utf8")!=content:
            raise ValueError("Repeat mismatch")
    else:
        with path.open("x",encoding="utf8") as stream:
            stream.write(content)
    print(perf_counter()-wall,process_time()-cpu,messages)
    for view in GRID:
        print(view,stats[view],result["study3"][view].get("equal_date_brier_gain"))

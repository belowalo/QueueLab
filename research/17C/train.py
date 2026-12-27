from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
for name in ("10C","15A","14C"):
    sys.path.insert(0,str(ROOT/"research"/name))
import adapter as a
import pilot as p
import generated as g
import shards
from paired_eval import Outcome
from threadpoolctl import threadpool_limits
import numpy as np
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from time import perf_counter, process_time
from unittest.mock import patch

OUTPUT = ROOT/"private/runs/17C"
CONFIG = json.loads(p.CONFIG.read_text(encoding="utf8"))
assert tuple(g.ARMS["primary"][4:]) == tuple((name,seed) for seed in a.SEEDS for name in a.ARMS)


def token_matrix(x):
    # Only generated plain aggregate coordinates, excluding side and counts.
    sides = np.where(x[:,0]==1,"ask","bid")
    return p.side_reflection(x[:,1:34], sides)


def training(split):
    keys, tokens, labels = [], [], []
    for slot, day in enumerate(split.roles["train"]):
        start = split.bounds[day][0]
        rng = np.random.default_rng([17031,slot])
        x = g.matrix(rng,120)
        keys.extend((day,start+(i//2)*g.STEP_NS,("ask","bid")[i%2]) for i in range(120))
        tokens.append(token_matrix(x))
        labels.extend((x[:,1] + rng.normal(size=120) > .8).astype(int))
    return keys, np.concatenate(tokens), np.array(labels)


def membership(keys, seed):
    nested = {q:p.label_subset(keys,q,seed) for q in (5,25,100)}
    if not set(nested[5]) < set(nested[25]) < set(nested[100]):
        raise ValueError("Non-nested labels")
    for q, idx in nested.items():
        rows = {keys[i] for i in idx}
        for day in sorted({k[0] for k in keys}):
            times = {t for d,t,_ in keys if d==day}
            pairs = {t for d,t,_ in rows if d==day}
            assert len(pairs)==(len(times)*q+99)//100
            assert all((day,t,s) in rows for t in pairs for s in ("ask","bid"))
    return nested


def paired_fit(train, seed):
    keys, x, y = train
    nested = membership(keys,seed)
    phases, shapes, reads = [], [], []
    original = p.forward
    class LabelAudit:
        def __getitem__(self, idx):
            reads.append(tuple(map(int,idx)))
            return y[idx]

    def inspect(weights, inputs, valid):
        if len(shapes) in (0,256,384):
            phases.append({k:v.copy() for k,v in weights.items()})
        shapes.append(inputs.shape)
        return original(weights,inputs,valid)

    with patch.object(p,"forward",inspect):
        models, scaler, receipt = p.run_fit(keys,x,LabelAudit(),CONFIG,seed,5)
    supervised = [idx for idx in reads if len(idx)==32]
    assert len(supervised)==384 and supervised[:128]==supervised[256:]
    assert all(set(idx)<=set(nested[5]) for idx in reads)
    assert len(shapes)==512 and set(shapes)=={(32,12,34)}
    assert all(np.array_equal(phases[0][k],phases[1][k]) for k in phases[0])
    assert all(np.array_equal(phases[0][k],phases[2][k]) for k in ("c","cb"))
    assert not np.array_equal(phases[0]["a"],phases[2]["a"])
    assert not np.array_equal(models["scratch"]["a"],models["pretrained"]["a"])
    membership_rows = {q:[keys[i] for i in idx] for q,idx in nested.items()}
    digest = sha256("\n".join(",".join(map(str,k)) for k in membership_rows[5]).encode()).hexdigest()
    assert digest==receipt["selected_keys_sha256"]
    receipt["batch_hash"] = sha256(np.asarray(supervised[:128],dtype="<i8").tobytes()).hexdigest()
    receipt["paired_initialization_verified"] = True
    receipt["forward_shapes_checked"] = len(shapes)
    receipt["allocated_parameters_hash"] = {
        name:sha256(b"".join(weights[k].astype("<f8").tobytes() for k in sorted(weights))).hexdigest()
        for name,weights in models.items()
    }
    return models,scaler,receipt,membership_rows


def predict_slot(fits, keys, x, reasons):
    if len(keys)!=len(set(keys)) or len(x)!=len(keys) or len(keys)!=len(reasons):
        raise ValueError("Broken schedule")
    take = [i for i,r in enumerate(reasons) if r is None]
    tokens = token_matrix(x[take])
    triples = [(keys[i].session,keys[i].t_ns,keys[i].side) for i in take]
    values = [[None]*6 for _ in keys]
    if not take:
        return values
    for j,(model,seed) in enumerate(g.ARMS["primary"][4:]):
        weights,scaler = fits[seed]
        arm = "scratch" if model==a.ARMS[0] else "pretrained"
        forecasts = p.predict(weights[arm],tokens,triples,scaler,12)
        for i,prob in zip(take,forecasts,strict=True):
            values[i][j] = float(prob)
    return values


def check_projection(design, projected, labels, training):
    arms = []
    for j,(model,seed) in enumerate(g.ARMS["primary"][4:]):
        stream = a.Stream(model,"clean","raw")
        rows = tuple(a.Forecast(k,stream,projected[k][j],reason) for k,reason in labels)
        arms.append(a.Arm(seed,stream,training[seed]["selected_keys_sha256"],rows))
    outcomes = tuple(Outcome(k,y,unknown_reason=reason) for (k,reason),y in labels.items())
    scored = a.score(design,outcomes,arms)
    daily = []
    for day in design.held_days:
        eligible = [(projected[k],y) for (k,reason),y in labels.items() if k.session==day and reason is None]
        if len(eligible)<design.minimum_rows:
            daily.append(None)
            continue
        daily.append(fsum(fsum((pr[j]-y)**2-(pr[j+1]-y)**2 for pr,y in eligible)/len(eligible)
                          for j in (0,2,4))/3)
    assert daily==scored["gain_by_slot"]
    return scored


def run(output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    start,cpu = perf_counter(),process_time()
    split = g.gate.Split()
    design = a.fixture_design(60)
    assert list(design.held_days)==list(split.roles["holdout"])
    train = training(split)
    fits, costs, sets = {}, {}, {}
    for seed in a.SEEDS:
        weights,scaler,costs[seed],sets[seed] = paired_fit(train,seed)
        fits[seed] = weights,scaler
    lineage = dict(synthetic=True,config=p.digest(p.CONFIG),code={f:p.digest(ROOT/"research"/f) for f in
        ("10C/pilot.py","10C/encoder.py","14C/adapter.py","15A/generated.py","15A/shards.py","17C/train.py")},
        subsets=sets,weights={s:c["allocated_parameters_hash"] for s,c in costs.items()})
    pin = g.gate.digest(g.gate.encode(lineage))
    (output/"lineage.json").write_bytes(g.gate.encode(lineage))
    params = g.fit()
    projected, hashes = {}, {}
    reduced = a.partitions(design)["holdout"].outcomes
    for slot in range(60):
        keys = g.roster(split,"primary",slot)
        prefix, rows = g.generated_forecasts("primary",slot,keys,params)
        x = g.matrix(np.random.default_rng([1502,slot,0]),g.N)
        values = predict_slot(fits,keys,x,[r[2] for r in rows])
        for i,row in enumerate(rows):
            row[4][4:] = values[i]
            row[0] = list(row[0])
        payload = dict(group="primary",slot=slot,kind="forecast",rows=rows,
                       models=g.ARMS["primary"],fit=pin,prefix_digest=prefix)
        shards.check_forecast(payload,"primary",slot,keys,pin)
        path = output/f"slot_{slot:02d}.json"
        path.write_bytes(g.gate.encode(payload))
        hashes[path.name] = p.digest(path)
        block = reduced[slot*120:(slot+1)*120]
        reduced_values = predict_slot(fits,keys[:120],x[:120],[r.unknown_reason for r in block])
        projected.update((row.key,probs) for row,probs in zip(block,reduced_values,strict=True))
    # Separate reduced 12A replay uses its own frozen eligibility and labels.
    labels = {(row.key,row.unknown_reason):row.depth_loss for row in reduced}

    known, gains = [], []
    for slot in range(60):
        path = output/f"slot_{slot:02d}.json"
        assert p.digest(path)==hashes[path.name]
        keys = g.roster(split,"primary",slot)
        rows = shards.check_forecast(json.loads(path.read_bytes()),"primary",slot,keys,pin)
        targets = g.generated_labels("primary",slot,keys)
        paired = [(r[4][4:],y) for r,(k,y) in zip(rows,targets,strict=True) if y is not None]
        known.append(len(paired))
        gains.append(fsum(fsum((pr[j]-y)**2-(pr[j+1]-y)**2 for pr,y in paired)/len(paired)
                          for j in (0,2,4))/3 if len(paired)>=g.LIMIT else None)
        if len(paired)>=g.LIMIT:
            keyed = {seed:({i:(v[2*j]-y)**2 for i,(v,y) in enumerate(paired)},
                           {i:(v[2*j+1]-y)**2 for i,(v,y) in enumerate(paired)})
                     for j,seed in enumerate(a.SEEDS)}
            assert a.paired_seed_delta(keyed)==gains[-1]
        assert [tuple(r[0][1:]) for r in rows[:120]] == [tuple(r.key[1:]) for r in reduced[slot*120:(slot+1)*120]]
    full_interval = a.interval_receipt(gains,level=.9875)
    receipt = check_projection(design,projected,labels,costs)
    result = dict(synthetic=True, model_pin=pin, predictions=hashes, costs=costs, known=known,
                  full_slots=gains, full_interval=full_interval, projected_receipt=receipt, wall=perf_counter()-start,
                  cpu=process_time()-cpu, peak_mib=p.peak_mib(), threads=p.threadpool_info()[0]["num_threads"])
    (output/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(sum(known),sum(n>=1080 for n in known),receipt["mean_gain"],result["wall"],result["peak_mib"])


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(ROOT/"private/runs/17C"/("repeat" if "--repeat" in sys.argv else "formal"))

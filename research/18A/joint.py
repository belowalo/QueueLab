"""Generated joint Warsaw suite. Adam Marszałek (2023), WSELOB-2017 v1,
https://doi.org/10.17632/3g4mhdp899.1 CC BY 4.0. Synthetic book, token and sharded loss adapters.
"""
from pathlib import Path
import sys
from unittest.mock import patch
from contextlib import closing
from math import fsum
from time import perf_counter
import producer

ROOT=producer.ROOT
BASE=producer.BASE
b=producer.transfer
sys.modules.pop("connect")
sys.path[:0]=[str(ROOT/"research/17A"),str(ROOT/"research/17C")]
import connect as a
import train as seq
import numpy as np

g, gate, gen = a.g, a.gate, a.gen
g.BASE=gate.BASE=BASE
require=g.require
require(g is producer.gate and seq.g is gen and b.gate is gate,"Different gate instances")
require(tuple(seq.p.COLUMNS)==tuple(a.r.COUNT_FIELDS[1:34]),"Aggregate schema mismatch")


def coords(features):
    keys=[row.key for row in features]
    require(len(set(keys))==len(keys) and all(k.instrument==g.SOURCES[0] for k in keys),"Primary ownership")
    x=np.asarray([row.count for row in features],dtype=float)
    require(x.shape==(len(keys),44) and np.array_equal(x[:,0],[k.side=="ask" for k in keys]),"Side or schema")
    return keys,x


def train_source(split):
    original=a.sample
    blocks=[]
    def capture(s,slot,n,held=False):
        require(not held and slot in (1,2,3,4,50,51,71,72),"Unexpected source slot")
        part=original(s,slot,n,held)
        if slot<=4:
            blocks.append(part)
        return part
    with patch.object(a,"sample",capture):
        pair,params=a.fit(split)
    keys,x=coords([f for block in blocks for f in block[0]])
    targets=[o for block in blocks for o in block[2]]
    require(keys==[o.key for o in targets] and len(keys)==480,"Training key mismatch")
    require(g.digest(g.encode([(o.key,o.depth_loss) for o in targets]))==params["roles"][0][2],
            "Primary train label lineage mismatch")
    train=([(k.session,k.t_ns,k.side) for k in keys],seq.token_matrix(x),
           np.array([o.depth_loss for o in targets],dtype=int))
    fits,receipts={},{}
    for seed in gen.SEEDS:
        weights,scale,receipt,members=seq.paired_fit(train,seed)
        fits[seed]=weights,scale
        receipt["scaler_sha256"]=g.digest(np.asarray(scale,dtype="<f8").tobytes())
        receipts[str(seed)]={"audit":receipt,"selected":members[5],"positive":int(train[2][seq.membership(train[0],seed)[5]].sum())}
    params.update(sequence=receipts,token_digest=g.digest(train[1].astype("<f8").tobytes()),
                  training_roster=g.digest(g.encode(keys)),config=seq.CONFIG)
    return pair,params,fits


def primary(split,pair,params,fits):
    clean,delayed,targets,excluded,trace=a.sample(split,92,600,True)
    keys,x=coords(clean)
    require(keys==[o.key for o in targets]==[v.key for v in delayed]==gen.roster(split,"primary",0),
            "Primary owner/key drift")
    require(excluded==[0,1],"Changed generated delay mask")
    clean_p=gen.stages.frozen_values(clean,params["pair"])
    lag=gen.stages.frozen_values(delayed,params["pair"])["count"]
    for rows,arm,p in ((clean,"count",clean_p["count"]),(clean,"full",clean_p["order-aware"]),(delayed,"count",lag)):
        actual={r.key:r.probability for r in pair.predict(rows)[arm]["calibrated"]}
        require(max(abs(actual[k]-v) for k,v in zip(keys,p,strict=True))<1e-12,"Pipeline mismatch")
    neural=seq.predict_slot(fits,keys,x,[None]*len(keys))
    rows=[]
    for i,key in enumerate(keys):
        values=[float(clean_p["count"][i]),float(clean_p["order-aware"][i]),params["calibrated_rate"],
                None if i in excluded else float(lag[i]),*neural[i]]
        rows.append([key,key.t_ns-1,None,"delay_gap" if i in excluded else None,values])
    prefix=g.digest(g.encode([trace,g.digest(seq.token_matrix(x).astype("<f8").tobytes()),
                              [[g.digest(np.asarray(row.count+row.extras,dtype="<f8").tobytes())
                                for row in view] for view in (clean,delayed)]]))
    return prefix,rows,[[row.key,row.depth_loss] for row in targets]


def oracle(primary,transfer,truth):
    result=a.independent(primary,truth["primary"])
    for group,rows in (("primary",primary),("transfer",transfer)):
        y={tuple(k):v for k,v in reversed(truth[group])}
        require(len(y)==1200 and list(y)[::-1]==[tuple(r[0]) for r in rows],"Owner/order mismatch")
        def loss(j):
            return fsum((r[4][j]-y[tuple(r[0])])**2 for r in rows)/len(rows)
        if group=="primary":
            effects=[loss(j)-loss(j+1) for j in (4,6,8)]
            result["4"]={"gain":fsum(effects)/3,"paired":len(y),"seeds":effects}
        else:
            result["5"]={"gain":loss(0)-loss(1),"left_brier":loss(0),"right_brier":loss(1),"paired":len(y)}
    return result


def run(name,source_pin):
    started=perf_counter()
    root=gate.lab(name)
    campaign=gate.initialize(root)
    b.BASE=g.checked_dir(BASE/"source")
    data,arms=b.load_predictions(source_pin)
    split=g.Split()
    require(tuple(split.roles["holdout"])==tuple(b.replay.split_api.Split().roles["holdout"]),"Calendar drift")
    pair,params,fits=train_source(split)
    require(set(fits)==set(gen.SEEDS) and len(gen.ARMS["primary"])==10,"Missing seed or forecast")
    params.update(campaign=campaign,transfer=data,source_pin=source_pin,
                  dependencies={str(path.relative_to(ROOT)):g.digest(path.read_bytes()) for path in
                                [Path(__file__),Path(producer.__file__),Path(b.__file__),Path(seq.__file__),
                                 Path(seq.p.__file__),Path(b.replay.__file__),Path(a.r.bridge.__file__),
                                 Path(b.tx.__file__),Path(seq.p.CONFIG)]})
    model=gate.save(root/"fit.json",params)["sha256"]
    primary_digest,primary_rows,labels=primary(split,pair,params,fits)
    target=gen.roster(split,"transfer",0)
    require(target==list(b.replay.split_api.Split().grid(b.replay.split_api.TARGET,target[0].session,"holdout")),
            "Wrong target slot")
    transfer_rows=b.mapped(target,0,arms)
    target_digest=g.digest(g.encode([source_pin,[(k,k.t_ns-b.replay.STEP) for k in target]]))
    forecasts={"primary":(primary_digest,primary_rows),"transfer":(target_digest,transfer_rows)}
    targets={"primary":labels,"transfer":b.endpoints(0,target)}
    def project(group,slot,keys,fit):
        require(slot==0 and g.encode(fit)==g.encode(params) and keys==[row[0] for row in forecasts[group][1]],"Adapter drift")
        return forecasts[group]
    def endpoints(group,slot,keys):
        require(slot==0 and keys==[row[0] for row in targets[group]],"Unpaired targets")
        return targets[group]
    with patch.object(gate,"generated_forecasts",project),patch.object(gate,"generated_labels",endpoints):
        trusted=gate.register(root,model,1)
    del targets,labels
    frozen=gate.preflight(root,trusted)
    for ref,group in zip(frozen["shards"],gen.GROUPS,strict=True):
        written=gate.open_pinned(root/"forecasts"/ref["name"],ref["forecast"])
        require(g.encode(written["rows"])==g.encode(forecasts[group][1]),"Owner forecast changed")
    original=gate.open_pinned
    opened={}
    def observe(path,ref):
        if path.parent.name=="targets":
            require([row["state"] for row in g.audit(root)]==["claimed","claimed"],"Read before claims")
        obj=original(path,ref)
        if path.parent.name=="targets":
            require(obj["group"] not in opened,"Repeated label read")
            opened[obj["group"]]=obj["rows"]
        return obj
    with patch.object(gate,"open_pinned",observe):
        result=gate.score(root,trusted)
    require(result["reads"]=={"primary":1,"transfer":1} and set(opened)==set(gen.GROUPS),"Grouped read failure")
    expected=oracle(primary_rows,transfer_rows,opened)
    for i,seed_score in enumerate(result["groups"]["primary"]["dates"][0]["contrasts"]["4"]["seed_scores"]):
        require(abs(seed_score["gain"]-expected["4"]["seeds"][i])<1e-12,"Seed pairing mismatch")
    for study,doc in expected.items():
        actual=result["groups"]["transfer" if study=="5" else "primary"]["dates"][0]["contrasts"][study]
        require(doc["paired"]==actual["paired"] and abs(doc["gain"]-actual["gain"])<1e-12,"Parity mismatch")
        for field in ("left_brier","right_brier"):
            if field in doc:
                require(abs(actual[field]-doc[field])<1e-12,"Component Brier mismatch")
    gate.save(root/"score.json",result)
    report={"generated_only":True,"release":trusted,"fit":model,"reads":result["reads"],"oracle":expected,
            "owners":{"primary":g.SOURCES[0],"transfer":g.TARGET},"elapsed_s":perf_counter()-started,
            "peak_bytes":gen.peak_bytes(),"pools":gen.check_pools(),"method":gen.METHOD}
    print(gate.save(root/"evidence.json",report),report["elapsed_s"],report["peak_bytes"])


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])

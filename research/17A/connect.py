"""Fictional 16C-to-15A integration only. No empirical adapter."""
from pathlib import Path
import sys
from contextlib import closing
from math import fsum
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"research"/name) for name in ("15A", "16C")]
import generated as gen
import shards as gate
import replay as r
from draft_models import Fold, date_weights, fit_intercept, make_predictions
from scipy.special import expit
import numpy as np

BASE = ROOT/"private/runs/17A"
g = gen.gate
g.BASE = BASE
require = g.require


def sample(split, slot, starts, held=False):
    day = split.roles["holdout"][0] if held else sorted(split.role_by_day)[slot-1]
    origin = split.bounds[day][0]
    book = r.tape(slot, starts)
    keys = [gen.Key(g.SOURCES[0], day, origin+j//2*r.STEP, ("ask","bid")[j%2])
            for j in range(starts*2)]
    if held:
        require(keys == gen.roster(split,"primary",0), "15A roster mismatch")
    clean, lag, targets, skipped, trace = [], [], [], [], []
    for key in keys:
        t = r.T + key.t_ns - origin
        a, reason, age = r.inputs(book,key,t,r.GRID["delay_0ms"])
        require(not reason, "Invalid clean prefix")
        clean.append(a)
        if held:
            b, issue, delayed_age = r.inputs(book,key,t,r.GRID["delay_100ms"])
            require(not issue and delayed_age > 100*r.MS, "Invalid delayed prefix")
            lag.append(b)
            trace.append([key,age,delayed_age])
        result = r.label_values(book.before(t),book.before(t+r.STEP),key.side)
        targets.append(gen.Outcome(key,result["depth_loss"],bool(result["better_quote_at_end"])))
    if held:
        ledger={(row["t_ns"],row["side"]): row for row in r.audit.ledger(book.fixture,lag_ns=100*r.MS,strict_phase=True)}
        require(len(ledger)==len(keys),"Bad audit roster")
        for i,key in enumerate(keys):
            row=ledger[r.T+i//2*r.STEP,key.side]
            require((row["t_ns"],row["side"]) == (r.T+i//2*r.STEP,keys[i].side)
                    and not row["clean_reasons"] and targets[i].depth_loss == row["loss"]
                    and targets[i].better_quote == row["better"], "Ledger mismatch")
            if row["input_reasons"]:
                skipped.append(i)
        require(i+1==1200,"Audit coverage")
    return clean,lag,targets,skipped,trace


def fit(split):
    folds, rows = [], []
    for role, slots in (("train",[1,2,3,4]),("tune",[50,51]),("calibrate",[71,72])):
        labels = []
        for slot in slots:
            data,_,y,_,_ = sample(split,slot,60)
            rows.extend(data)
            labels.extend(y)
        folds.append(Fold(role,tuple(labels)))
    pair=gen.fit_reference_pair(*folds,rows)
    train=folds[0].outcomes
    w=date_weights([o.key for o in train])
    rate=fsum(v*o.depth_loss for v,o in zip(w,train,strict=True))/fsum(w)
    ids=[o.key for o in folds[-1].outcomes]
    offset=fit_intercept(folds[-1],make_predictions(ids,[rate]*len(ids)))
    params={}
    for arm,model,cal in zip(gen.stages.ARMS,pair.models,pair.calibrators,strict=True):
        imp,sc,clf=[m for _,m in model.steps]
        params[arm]={"median":imp.statistics_.tolist(),"mean":sc.mean_.tolist(),"scale":sc.scale_.tolist(),
                     "coef":clf.coef_[0].tolist(),"bias":float(clf.intercept_[0]),"offset":cal.intercept}
    return pair, {"pair":params,"calibrated_rate":float(offset.transform([rate])[0]),
                  "train_rate":rate,"offset":offset.intercept,"shared_c":pair.selected_c,
                  "roles":[[f.role,len(f.outcomes),g.digest(g.encode([(o.key,o.depth_loss) for o in f.outcomes]))] for f in folds],
                  "design":gen.PLAN,"code":gen.code_pins(),"adapter":g.digest(Path(__file__).read_bytes()),
                  "replay":g.digest(Path(r.__file__).read_bytes()),"method":gen.METHOD}


def primary(split,pair,params):
    clean,lag,y,missing,trace=sample(split,92,600,True)
    keys=[x.key for x in clean]
    require(missing==[0,1],"Unexpected independent phase mask")
    values=gen.stages.frozen_values(clean,params["pair"])
    delayed=gen.stages.frozen_values(lag,params["pair"])["count"]
    for data,forecast,arm in ((clean,values["count"],"count"),(lag,delayed,"count"),(clean,values["order-aware"],"full")):
        native={p.key:p.probability for p in pair.predict(data)[arm]["calibrated"]}
        require(max(abs(native[k]-p) for k,p in zip(keys,forecast,strict=True))<1e-12,"Pipeline mismatch")
    matrix=np.column_stack([values["count"],values["order-aware"],np.full(1200,params["calibrated_rate"]),delayed])
    for seed in gen.SEEDS:
        x=np.random.default_rng(seed).normal(size=1200)
        matrix=np.column_stack([matrix,expit(x),expit(.8*x)])
    rows=[]
    for i,(key,probs) in enumerate(zip(keys,matrix.tolist(),strict=True)):
        if i in missing:
            probs[3]=None
        rows.append([key,key.t_ns-1,None,"delay_gap" if i in missing else None,probs])
    prefix=g.digest(g.encode([trace,[[g.digest(np.asarray(row.count+row.extras,dtype="<f8").tobytes())
                                     for row in view] for view in (clean,lag)]]))
    return prefix,rows,[[o.key,o.depth_loss] for o in y],trace


def independent(rows,labels):
    reference={tuple(k):y for k,y in reversed(labels)}
    require(len(reference)==len(rows)==1200 and list(reference)[::-1]==[tuple(r[0]) for r in rows],"Key order")
    out={}
    for study,(a,b) in enumerate(((0,1),(2,0),(3,0)),1):
        keys=[tuple(row[0]) for row in rows if row[4][a] is not None and row[4][b] is not None]
        pred={tuple(row[0]):row[4] for row in rows}
        losses=[sum((pred[k][j]-reference[k])**2 for k in keys)/len(keys) for j in (a,b)]
        out[str(study)]={"paired":len(keys),"left_brier":losses[0],"right_brier":losses[1],
                         "gain":losses[0]-losses[1],"mask":g.digest(g.encode(keys))}
    return out


def run(name):
    start=perf_counter()
    require(g.NAME.fullmatch(name),"Simple lab name required")
    root=g.checked_dir(BASE)/name
    campaign=gate.initialize(root)
    split=g.Split()
    pair,params=fit(split)
    params["campaign"]=campaign
    model=gate.save(root/"fit.json",params)["sha256"]
    for folder in ("forecasts","targets"):
        (root/folder).mkdir()
    refs=[]
    for group,slot in gate.planned(1):
        keys=gen.roster(split,group,slot)
        if group=="primary":
            prefix,rows,labels,trace=primary(split,pair,params)
            original_rows=rows
            gate.save(root/"prefix.json",trace)

            changed=sum(row[4][3] is not None and row[4][3]!=row[4][0] for row in rows)
        else:
            prefix,rows=gen.generated_forecasts(group,slot,keys,params)
            labels=gen.generated_labels(group,slot,keys)
        filename=gate.filename(group,slot)
        payload=gate.box(group,slot,"forecast",rows)
        payload.update(models=gen.ARMS[group],fit=model,prefix_digest=prefix)
        refs.append({"name":filename,"keys":g.digest(g.encode(keys)),
                     "forecast":gate.save(root/"forecasts"/filename,payload),
                     "label":gate.save(root/"targets"/filename,gate.box(group,slot,"binary",labels))})
    del labels,rows,payload
    release={"schema":"generated-15a-v1","method":gen.METHOD,"campaign":campaign,"formal_groups":gen.ARMS,
             "fit":model,"days":1,"shards":refs,"draft":gen.PLAN,"code":gen.code_pins()}
    trusted=gate.save(root/"release.json",release)["sha256"]
    with closing(g.connect(root)) as db:
        with db:
            db.execute("INSERT INTO freeze VALUES(1,?)",(trusted,))
    original=gate.open_pinned
    reads=[]
    def tap(path,ref):
        payload=original(path,ref)
        if path.parent.name=="targets":
            require([v["state"] for v in g.audit(root)]==["claimed","claimed"],"Unclaimed target")
            reads.append(path.name)
            if payload["group"]=="primary":
                captured.extend(payload["rows"])
        return payload
    captured=[]
    gate.open_pinned=tap
    try:
        result=gate.score(root,trusted)
    finally:
        gate.open_pinned=original
    require(reads==[gate.filename(group,0) for group in gen.GROUPS],"Unexpected target pass")
    expected=independent(original_rows,captured)
    gate.save(root/"oracle.json",expected)
    day=result["groups"]["primary"]["dates"][0]
    error={}
    for study,doc in expected.items():
        actual=day["contrasts"][study]
        require(actual["paired"]==doc["paired"],"Mask mismatch")
        error[study]=max(abs(doc[k]-actual[k]) for k in ("left_brier","right_brier","gain"))
        require(error[study]<1e-12,"Loss mismatch")
    gate.save(root/"score.json",result)
    report={"synthetic_only":True,"release":trusted,"errors":error,"reads":result["reads"],
            "changed":changed,"runtime":perf_counter()-start,"peak":gen.peak_bytes(),"pools":gen.check_pools(),
            "fixture_only":"Generated event vectors and endpoint comparisons. No market observations."}
    gate.save(root/"report.json",report)
    print(report)


if __name__=="__main__":
    run(sys.argv[1])

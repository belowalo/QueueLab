"""Generated-only grouped scoring for Studies 1–4."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, log, exp
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[2]
for folder in ("14C","10C"):
    sys.path.insert(0, str(ROOT / "research" / folder))
import adapter
from adapter import Forecast, Stream, ARMS, SEEDS, fixture_design, partitions
from ladder import fit_ladder, fitting_block
from pilot import label_subset
from scoring import PRIMARY, CONTROL_PAIRS, score_ladder, interval_receipt, as_predictions
from paired_eval import index, validate_prediction, pair_predictions, paired_report, risk_coverage

COUNT, FULL = PRIMARY
RATE = Stream("train_prevalence","clean","calibrated")
IMBAL = Stream("imbalance","clean","raw")
DELAYS = [f"delay_{v}ms" for v in (0,10,100,500,1000)]
BATCHES = [f"batch_{v}ms_phase_{p}" for v in (10,100,500,1000) for p in (0,v//2)]
VIEWS = DELAYS + BATCHES
PLAIN = Stream("plain","clean","calibrated")
CONTROL = set(PRIMARY).union(*CONTROL_PAIRS.values())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def subsets(keys, seed):
    triples = [(k.session,k.t_ns,k.side) for k in keys]
    return {q:tuple(keys[i] for i in label_subset(triples,q,seed)) for q in (5,25,100)}


def validate_members(keys, manifests):
    expected = {(seed,arm) for seed in SEEDS for arm in ARMS}
    require(manifests.keys()==expected, "Incomplete subset roster")
    for seed in SEEDS:
        expected_sets = subsets(keys,seed)
        for arm in ARMS:
            supplied = manifests[seed,arm]
            require(supplied.keys()==expected_sets.keys(), "Wrong fractions")
            for q, members in supplied.items():
                require(len(members)==len(expected_sets[q]) and set(members)==set(expected_sets[q]),
                        "Wrong training membership")


def checked(rows, stream, roster):
    identity, preds = as_predictions(rows)
    require(identity==stream and index(preds,"forecast").keys()==roster, "Forecast roster mismatch")
    for p in preds:
        require(type(p.probability) is not bool, "Boolean probability")
        validate_prediction(p)
    return preds


def contrast(design, labels, left, right, common=None):
    if isinstance(left,str) or isinstance(right,str):
        return {"unavailable":left if isinstance(left,str) else right}
    if common is not None:
        right = tuple(p if p.key in common else replace(p,probability=None,unavailable_reason="outside_grid")
                      for p in right)
    paired = pair_predictions(labels,left,right,minimum_per_date=design.minimum_rows)
    report = paired_report(paired)
    if len(report["daily"]) < design.minimum_dates[-1]:
        return {"unavailable":"date_floor","coverage":paired.coverage}
    slots = [report["daily"].get(day,{}).get("brier_gain") for day in design.held_days]
    return report | {"slots":slots}


def diagnostics(pair):
    result = {}
    for side in ("reference","candidate"):
        logits = [log(p/(1-p)) for row in pair.rows
                  for p in [min(1-1e-15,max(1e-15,getattr(row,side)))]]
        positives = sum(row.y for row in pair.rows)
        intercept = None
        if 0 < positives < len(logits):
            lo, hi = -60.,60.
            for _ in range(55):
                mid = (lo+hi)/2
                if fsum(1/(1+exp(-x-mid)) for x in logits) < positives:
                    lo = mid
                else:
                    hi = mid
            intercept = (lo+hi)/2
        result[side] = intercept
    result["risk"] = risk_coverage(pair)
    result["examples"] = {
        name:[list(r.key) for r in pair.rows if predicate(r)][:3]
        for name,predicate in (("better",lambda r:r.better_quote),
                               ("false_alarm",lambda r:r.candidate>=.5 and not r.y))
    }
    return result


class SharedJoin:
    def __init__(self, design, training_keys, load):
        self.design = design
        self.training_keys = training_keys
        self.load = load
        self.spent = False

    def run(self, streams, arms, members):
        if self.spent:
            raise RuntimeError("Spent generated join")
        d = self.design
        require(d==fixture_design(d.starts), "Fictional design only")
        roster = set(d.roster("holdout"))
        require(streams.keys()==CONTROL | {RATE,IMBAL,PLAIN,*VIEWS}, "Stream roster")
        streams = {key:rows if isinstance(rows,str) else tuple(rows) for key,rows in streams.items()}
        arms = arms if isinstance(arms,str) else tuple(replace(a,rows=tuple(a.rows)) for a in arms)
        preds = {}
        for key, rows in streams.items():
            if isinstance(rows,str):
                require(key in VIEWS and rows.strip(), "Invalid exclusion")
                preds[key] = rows
            else:
                stream = replace(COUNT,scenario=key) if key in VIEWS else key
                preds[key] = checked(tuple(rows),stream,roster)
        require(preds[DELAYS[0]]==preds[COUNT] or
                index(preds[DELAYS[0]],"zero")==index(preds[COUNT],"clean"), "Zero delay parity")
        if isinstance(arms,str):
            require(bool(arms.strip()) and not members,"Invalid Study 4 exclusion")
        else:
            validate_members(self.training_keys,members)
            identities = set()
            for arm in arms:
                ident = arm.seed,arm.stream.model
                require(ident in members and ident not in identities and type(arm.seed)==int and
                        arm.stream==Stream(ident[1],"clean","raw"),"Bad encoder arm")
                identities.add(ident)
                checked(arm.rows,arm.stream,roster)
                require(arm.subset_digest==membership_hash(members[ident][5]),"Wrong subset digest")
            require(identities==members.keys(),"Missing seed")

        self.spent = True
        labels = tuple(self.load())
        require(index(labels,"labels").keys()==roster,"Wrong label schedule")
        ladder = score_ladder(d,labels,[p for key in CONTROL for p in streams[key]])
        second = contrast(d,labels,preds[RATE],preds[COUNT])
        if "slots" in second:
            second["interval"] = interval_receipt(second["slots"],.9875)
            second["diagnostics"] = diagnostics(pair_predictions(labels,preds[RATE],preds[COUNT],
                                                                   minimum_per_date=d.minimum_rows))
        second["imbalance"] = contrast(d,labels,preds[IMBAL],preds[COUNT])
        second["raw_prevalence"] = ladder["raw_prevalence_minus_count"]
        common = set(roster)
        for view in VIEWS:
            if not isinstance(preds[view],str):
                common.intersection_update(p.key for p in preds[view] if p.probability is not None)
        third = {"plain_minus_count":contrast(d,labels,preds[PLAIN],preds[COUNT]),
                 "count_minus_full":ladder["study1_primary"]["equal_date_brier_gain"]}
        for view in VIEWS:
            report = contrast(d,labels,preds[view],preds[COUNT])
            if view=="delay_100ms" and "slots" in report:
                report["interval"] = interval_receipt(report["slots"],.9875)
            third[view] = report
        third["common"] = {view:contrast(d,labels,preds[view],preds[COUNT],common) for view in VIEWS}
        fourth = {"unavailable":arms} if isinstance(arms,str) else adapter.score(d,labels,arms)
        return dict(synthetic=True,study1=ladder,study2=second,study3=third,study4=fourth)


def membership_hash(keys):
    return sha256(json.dumps(sorted(keys),separators=(",",":")).encode()).hexdigest()


def generate():
    d = fixture_design(12)
    parts = partitions(d)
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
    for i,view in enumerate(VIEWS):
        # Fictional feature perturbations exercise the scoring interface, not a feed replay.
        altered = tuple(replace(row,count=(row.count[0],row.count[1]+i*.02,*row.count[2:]))
                        for j,row in enumerate(features) if not i or j != 30)
        streams[view] = [r for r in model.predict(altered,scenario=view) if r.stream==replace(COUNT,scenario=view)]
    arms, members = [], {}
    for seed in SEEDS:
        for name in ARMS:
            stream = Stream(name,"clean","raw")
            subset = subsets(keys,seed)
            members[seed,name] = subset
            forecasts = tuple(Forecast(k,stream,.25+(j*seed%13)/100+(.02 if name==ARMS[1] else 0))
                              for j,k in enumerate(d.roster("holdout")))
            arms.append(adapter.Arm(seed,stream,membership_hash(subset[5]),forecasts))
    return SharedJoin(d,keys,lambda:parts["holdout"].outcomes),dict(streams),tuple(arms),members


if __name__ == "__main__":
    join, streams, arms, members = generate()
    report = join.run(streams,arms,members)
    path = ROOT/"private/runs/15C/generated.json"
    content = json.dumps(report,sort_keys=True,allow_nan=False)
    if path.exists():
        require(path.read_text(encoding="utf8")==content,"Repeat drift")
    else:
        with path.open("x",encoding="utf8") as out:
            out.write(content)
    print(report["study1"]["study1_primary"]["equal_date_brier_gain"],report["study2"]["equal_date_brier_gain"],
          report["study3"]["delay_100ms"]["equal_date_brier_gain"],report["study4"]["mean_gain"])

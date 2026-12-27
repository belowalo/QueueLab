"""Generated-only transfer campaign. No archive or empirical entry point."""
import sys
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import json
from math import fsum
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"research/16B"))
import integration as replay
sys.path.insert(0, str(ROOT/"research/15A"))
import generated as gen
import shards as gate
from bridge import audit
from transfer import TransferGate
import transfer as tx

BASE = ROOT / "private/runs/17B"
gen.gate.BASE = BASE
gate.BASE = BASE
require = gen.require


def freeze_models():
    """Stop 16B after the 14D lock, before invoking the truth callback."""
    evidence = {}
    train = tx.train_sources
    lock = TransferGate.lock_predictions

    class Locked(Exception):
        pass

    def fit(g, producer):
        def sources(role):
            if role not in ("train","tune","calibrate"):
                raise ValueError("held role in fitting")
            for row in producer(role):
                require(row.key[0] in replay.split_api.SOURCES, "foreign training instrument")
                yield row
        models, receipt = train(g, sources)
        evidence["fit"] = receipt
        evidence["weights"] = {
            arm: {"C": m.classifier.C, "coef":m.classifier.coef_.tolist(),
                  "intercept":m.classifier.intercept_.tolist(), "offset":m.offset,
                  "median":m.transform.median.tolist(),"center":m.transform.center.tolist(),
                  "scale":m.transform.scale.tolist(),"train_keys":m.train_key_hash,
                  "calibration_keys":m.calibration_key_hash}
            for arm,m in models.items()}
        for arm, parameters in evidence["weights"].items():
            require(tx.prior.digest(parameters)==receipt["models"][arm],"model seal mismatch")
        return models, receipt

    def seal(g, forecasts):
        lock(g, forecasts)
        evidence["probabilities"] = forecasts

    def stop(g, callback):
        require("probabilities" in evidence, "early truth")
        raise Locked()

    with (patch.object(tx,"train_sources",fit), patch.object(TransferGate,"lock_predictions",seal),
          patch.object(TransferGate,"target_labels",stop)):
        try:
            replay.run()
        except Locked:
            return evidence
    raise ValueError("unexpected truth access")


def save_source():
    data = freeze_models()
    data["probabilities"] = {arm: sorted(rows.items()) for arm, rows in data["probabilities"].items()}
    raw = gen.gate.encode(data)
    with (BASE/"source.json").open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def load_predictions(trusted):
    path = BASE/"source.json"
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==trusted, "source pin mismatch")
    data = json.loads(raw)
    arms = {}
    for arm, values in data.pop("probabilities").items():
        arms[arm] = {tuple(k):p for k,p in values}
        require(len(arms[arm]) == len(values), "duplicate key")
    receipt = data["fit"]
    for arm, parameters in data["weights"].items():
        require(tx.prior.digest(parameters)==receipt["models"][arm], "changed source parameters")
    check_mapping(arms, replay.split_api.Split(),receipt)
    return data, arms


def check_mapping(arms, split, receipt):
    days = split.roles["holdout"]
    expected = [k for slot, day in enumerate(days) if slot != 8
                for k in split.grid(replay.split_api.TARGET,day,"holdout")]
    require(set(arms)==set(tx.ARMS), "missing model")
    for p in arms.values():
        require(set(p)==set(expected),"wrong transfer keys")
    require(tx.prior.digest(sorted(expected))==receipt["mask_hash"],"mask mismatch")
    require(tx.prior.digest([(k,[arms[a][k] for a in sorted(arms)]) for k in sorted(expected)])
            == receipt["prediction_hash"],"prediction mismatch")
    require(tx.prior.digest([(k,k[2]-replay.STEP) for k in expected])==receipt["prefix_hash"],
            "unexpected actual last-event times")


def mapped(keys,slot,probabilities):
    rows = []
    for i,key in enumerate(keys):
        require(key[0]==replay.split_api.TARGET and key[3]==("ask","bid")[i%2],"side/instrument drift")
        if slot == 8:
            require(all(tuple(key) not in p for p in probabilities.values()),"missing date got forecasts")
            reason, values = "session_missing", [None,None]
        else:
            reason = None
            values = [probabilities[a][tuple(key)] for a in ("pekao","four")]
        rows.append([key,key[2]-1,reason,None,values])
    return rows


def endpoints(slot,keys):
    if slot==8:
        return [[k,None] for k in keys]
    day = keys[0][1]
    book = replay.book(replay.split_api.TARGET,day)
    start = keys[0][2]
    known = {}
    for item in audit.ledger(book.fixture,strict_phase=True):
        key = (replay.split_api.TARGET,day,start + item["t_ns"]-replay.T,item["side"])
        require(item["paired"] and key not in known,"invalid generated endpoint")
        known[key] = item["loss"]
    require(set(known)==set(keys),"outcome mismatch")
    return [[key,known[tuple(key)]] for key in keys]


def campaign(name,source_pin):
    started = perf_counter()
    data, arms = load_predictions(source_pin)
    split = replay.split_api.Split()
    dates = split.roles["holdout"]
    require(tuple(gen.gate.Split().roles["holdout"])==tuple(dates),"slot drift")
    root = gate.lab(name)
    identity = gate.initialize(root)
    params = gen.fit()
    dependencies = [Path(__file__),ROOT/"research/16B/integration.py",ROOT/"research/15B/bridge.py",
                    ROOT/"research/14B/eligibility.py", ROOT/"research/14D/transfer.py",
                    ROOT/"research/10D/transfer_split.py",ROOT/"research/10D/demo_transfer.py",
                    ROOT/"src/queuelab/warsaw_book/__init__.py",ROOT/"src/queuelab/warsaw_targets/__init__.py"]
    params.update(campaign=identity, transfer_evidence=data, source_pin=source_pin,
                  integration_pins={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                                    for p in dependencies})
    fit_pin = gate.save(root/"fit.json",params)["sha256"]
    original_x, original_y = gate.generated_forecasts, gate.generated_labels

    def forecast(group,slot,keys,params):
        if group=="primary":
            return original_x(group,slot,keys,params)
        require(keys == list(split.grid(replay.split_api.TARGET,dates[slot],"holdout")),"mapping drift")
        rows = mapped(keys,slot,arms)
        prefix = gen.gate.digest(gen.gate.encode([source_pin,slot,[(k,k[2]-replay.STEP) for k in keys if slot!=8]]))
        return prefix, rows

    def produce_label(group,slot,keys):
        return original_y(group,slot,keys) if group=="primary" else endpoints(slot,keys)

    with patch.object(gate,"generated_forecasts",forecast),patch.object(gate,"generated_labels",produce_label):
        release = gate.register(root,fit_pin,60)
    daily = {}
    opened = []
    original_open = gate.open_pinned
    reserved = []

    def capture(path,ref):
        if path.parent.name=="targets":
            require(reserved==[True] and path.name not in opened,"premature or repeated label access")
            opened.append(path.name)
        payload = original_open(path,ref)
        if path.parent.name=="targets" and payload["group"]=="transfer":
            index = payload["slot"]
            require(index not in daily,"duplicate transfer date")
            pairs = []
            for key,y in reversed(payload["rows"]):
                if y is None:
                    require(index==8,"unexpected label gap")
                    continue
                pairs.append(tuple((arms[a][tuple(key)]-y)**2 for a in ("pekao","four")))
            daily[index]=[fsum(p[i] for p in pairs)/len(pairs) for i in (0,1)] if pairs else None
        return payload

    with patch.object(gate,"open_pinned",capture):
        result = gate.score(root,release,after_claim=lambda:reserved.append(True))
    report = result["groups"]["transfer"]
    study = report["studies"]["5"]
    require(len(opened)==120 and len(daily)==60 and study["usable_dates"]==59,"inventory drift")
    for i,day in enumerate(report["dates"]):
        require(day["slot"]==i+1 and day["session"]==dates[i],"incorrect date")
        comparison = day["contrasts"]["5"]
        if i==8:
            require(daily[i] is None and study["slots"][i] is None and day["known"]==0,"missing slot shifted")
        else:
            require(comparison["paired"]==1200 and daily[i]==[comparison["left_brier"],comparison["right_brier"]],
                    "independent daily mismatch")
    independent = fsum(v[0]-v[1] for v in daily.values() if v)/59
    require(independent==study["equal_date_gain"],"paired mean mismatch")
    gate.save(root/"score.json",result)
    evidence = {"generated_only":True,"live":False,"fit":fit_pin,"release":release,
                "source":source_pin,"reads":result["reads"],"independent_gain":independent,
                "recomputed_side_keys":70800,"missing_ordinal":9,"daily_hash":tx.prior.digest(list(daily.values())),
                "wall_seconds":perf_counter()-started,"peak_bytes":gen.peak_bytes()}
    gate.save(root/"crosscheck.json",evidence)
    print(json.dumps(evidence,sort_keys=True))


if __name__=="__main__":
    with tx.threadpool_limits(limits=1):
        if sys.argv[1:]==["fit"]:
            print(save_source())
        elif len(sys.argv)==4 and sys.argv[1]=="campaign":
            campaign(sys.argv[2],sys.argv[3])
        else:
            raise SystemExit("fit | campaign LAB SOURCE_SHA256")

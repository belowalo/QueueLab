"""Private forecast diagnostic for the locked six development dates."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from queuelab.warsaw_targets import DAYS, grid

FILES = {
    "07C/panel/features.csv": "1d6f287e9e2749ed6b95bc8550d3e8e78edfcf2547c0cd97f096b23de45088d6",
    "07C/panel/labels.csv": "d05da70bc454546dcc34ce27ca1326a0d207f9c46eb2b62ddbe0de3c36f039de",
    "07-baseline/predictions.csv": "97676c94c23908d905c79675a49cb0d88eebab9a3cf22427695910cd9198be84",
    "12C/grid/predictions.csv": "7e8e142298b3c19d074b5043bded82a39f9d1c0621cbd842a335bca0a1e3d875",
}
ARMS = {"baseline": ("constant","aggregate","aggregate_with_count","order_aware"),
        "history": ("linear_history","scratch","tcn")}
PAIRS = {"baseline": (("aggregate_with_count","order_aware"),("constant","aggregate_with_count"),
                      ("aggregate","aggregate_with_count")),
         "history": (("linear_history","tcn"),("scratch","tcn"))}
HELD = DAYS[3:]


def require(condition):
    if not condition:
        raise ValueError("Locked cohort, scope or value check failed")


def read(name):
    path = ROOT / "private/runs" / name
    require(hashlib.sha256(path.read_bytes()).hexdigest() == FILES[name])
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def indexed(rows, expected):
    table = {}
    for row in rows:
        key = row["day"], int(row["t_ns"]), row["side"]
        require(key in expected and key not in table)
        table[key] = row
    require(table.keys() == expected)
    return table


def threshold(spreads, prefix, day):
    require(bool(prefix) and max(prefix) < day)
    train = [v for (d, t), v in spreads.items() if d in prefix and v is not None]
    require(bool(train))
    return median(train), len(train)


def reliability(truth, probs):
    require(len(truth) == len(probs))
    bins = [[] for _ in range(10)]
    for y,p in zip(truth, probs, strict=True):
        require(y in (0,1) and 0 <= p <= 1)
        bins[min(int(10*p),9)].append((y,p))
    records = []
    for i, items in enumerate(bins):
        records.append(dict(lower=i/10, n=len(items),
                            predicted=mean(p for y,p in items) if items else None,
                            observed=mean(y for y,p in items) if items else None))
    n = len(truth)
    return dict(n=n, positives=sum(truth), prevalence=mean(truth) if n else None,
                gap=mean(probs)-mean(truth) if n else None,
                brier=mean((p-y)**2 for y,p in zip(truth, probs, strict=True)) if n else None,
                ece=sum(b["n"]*abs(b["predicted"]-b["observed"]) for b in records if b["n"])/n if n else None,
                bins=records)


def sensitivity(daily):
    if len(daily) != 3 or any(v is None for v in daily.values()):
        return None
    return dict(average=mean(daily.values()), omit={
        day:mean(v for d,v in daily.items() if d!=day) for day in daily})


def score(family, pools, spreads, truth):
    folds = {}
    for day in HELD:
        prefix = DAYS[:DAYS.index(day)] if family=="baseline" else DAYS[:3]
        cut, used = threshold(spreads, prefix, day)
        rows = sorted(k for k in truth if k[0]==day)
        groups = {"all":rows, "tight":[], "wide":[], "missing":[]}
        for k in rows:
            value = spreads[k[:2]]
            groups["missing" if value is None else "tight" if value <= cut else "wide"].append(k)
        regimes = {}
        for band, keys in groups.items():
            metrics = {}
            for seed, preds in pools.items():
                metrics[seed] = {arm:reliability([truth[k] for k in keys],
                                                 [float(preds[k][arm]) for k in keys])
                                 for arm in ARMS[family]}
            differences = {a+"-"+b:mean(m[a]["brier"]-m[b]["brier"] for m in metrics.values())
                           if keys else None for a,b in PAIRS[family]}
            regimes[band] = dict(n=len(keys), positives=sum(truth[k] for k in keys),
                                 metrics=metrics, gains=differences)
        folds[day] = dict(prefix=prefix, threshold=cut, training_times=used,
                          missing_training_times=600*len(prefix)-used, regimes=regimes)
    summary = {}
    for band in ("all","tight","wide","missing"):
        summary[band] = {a+"-"+b:sensitivity({day:f["regimes"][band]["gains"][a+"-"+b]
                                              for day,f in folds.items()}) for a,b in PAIRS[family]}
    return dict(folds=folds, summary=summary)


def main():
    scheduled = {(day,t,s) for day in DAYS for t in grid(day)[:-1] for s in ("ask","bid")}
    held = {k for k in scheduled if k[0] in HELD}
    features, labels, baseline, history = FILES
    spreads = {}
    for k,row in indexed(read(features), scheduled).items():
        value = float(row["spread"]) if row["spread"] else None
        require(value is None or math.isfinite(value))
        require(spreads.setdefault(k[:2],value) == value)
    truth = {k:int(row["depth_loss"]) for k,row in indexed(read(labels),scheduled).items()}
    require(set(truth.values()) == {0,1})
    sets = defaultdict(list)
    for row in read(history):
        require(row["instrument"] == "PEKAO" and row["seed"] in ("17","41","83"))
        if row["label_percent"] == "100":
            sets[row["seed"]].append(row)
    require(set(sets) == {"17","41","83"})
    models = {"baseline":{"locked":indexed(read(baseline),held)},
              "history":{seed:indexed(rows,held) for seed,rows in sets.items()}}
    report = dict(inputs=FILES, source="Adam Marszałek (2023), WSELOB-2017 V1 https://doi.org/10.17632/3g4mhdp899.1 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ Changes: paired forecasts, fixed reliability bins and prior-spread regimes.",
                  design=hashlib.sha256(Path(__file__).with_name("design.md").read_bytes()).hexdigest())
    for family, pools in models.items():
        report[family] = score(family,pools,spreads,truth)
        for day, fold in report[family]["folds"].items():
            print(family,day,fold["threshold"],[(name,b["n"],b["positives"]) for name,b in fold["regimes"].items()])
        for band, values in report[family]["summary"].items():
            print(band,[(k,round(v["average"],6),round(min(v["omit"].values()),6),round(max(v["omit"].values()),6)) for k,v in values.items() if v])
        for arm in ARMS[family]:
            rows = [m[arm] for f in report[family]["folds"].values() for m in f["regimes"]["all"]["metrics"].values()]
            print(arm,*(round(mean(row[k] for row in rows),6) for k in ("brier","gap","ece")))
    path = ROOT / "private/runs/13C/diagnostics.json"
    content = json.dumps(report,indent=2,allow_nan=False)
    if path.exists():
        require(path.read_text(encoding="utf-8")==content)
    else:
        with path.open("x",encoding="utf-8") as stream:
            stream.write(content)


if __name__ == "__main__":
    main()

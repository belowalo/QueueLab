"""Read-only six-session comparison. See design.md for provenance."""
import os
from pathlib import Path
import sys
import hashlib
import json
from math import fsum
import platform

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"private/runs/18C"
ARCHIVE = ROOT/"private/runs/07-baseline/predictions.csv"
ABLATION = ROOT/"private/runs/08C/results/predictions.csv"
PANEL = ROOT/"private/runs/07C/panel"
PINS = {
    ARCHIVE:"97676c94c23908d905c79675a49cb0d88eebab9a3cf22427695910cd9198be84",
    ABLATION:"9c5c3f23033adeb70d38098a989354134c8356c39baa26051536331130cb8a08",
    PANEL/"features.csv":"1d6f287e9e2749ed6b95bc8550d3e8e78edfcf2547c0cd97f096b23de45088d6",
    PANEL/"labels.csv":"d05da70bc454546dcc34ce27ca1326a0d207f9c46eb2b62ddbe0de3c36f039de",
    ROOT/"research/options/warsaw_baseline.py":"cdfcf74d3dfed18ccae68eb6366ce6220be9ea79ad4ecabaf6029c10fd74a0e7",
    ROOT/"research/08C/ablate.py":"8db59b089f140be3bc5d48838b9f1a1b4d8e0d278932c038547266ec1862626e",
}
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
sys.path.insert(0,str(ROOT/"research/08C"))
import ablate as old
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from threadpoolctl import threadpool_info


def verify():
    for path, expected in PINS.items():
        if old.digest(path)!=expected:
            raise ValueError(f"Unverified input {path.name}")


def align(table, expected):
    result = table.set_index(list(old.KEY),verify_integrity=True)
    if set(result.index)!=set(expected):
        raise ValueError("Wrong prediction keys")
    return result.loc[expected]


def compare(pred, ref, y):
    if pred.shape!=ref.shape or pred.shape!=y.shape or not np.isfinite([pred,ref,y]).all():
        raise ValueError("Bad score alignment")
    delta=np.abs(pred-ref)
    brier=abs(float(np.mean((pred-y)**2)-np.mean((ref-y)**2)))
    return dict(max_delta=float(delta.max()), failures=int((delta>1e-12).sum()),
                brier_delta=brier, brier_pass=brier<=1e-9)


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes(order="C")).hexdigest()


def run():
    verify()
    _, data = old.read_panel()
    x = old.orient(data)
    y = data.depth_loss.to_numpy(dtype=int)
    keys = data.loc[data.day.isin(old.DAYS[3:]),list(old.KEY)].set_index(list(old.KEY)).index
    def read(path):
        return align(pd.read_csv(path,dtype={"day":str},float_precision="round_trip"),keys)
    original, saved = read(ARCHIVE),read(ABLATION)
    pools = threadpool_info()
    if not pools or any(pool["num_threads"]!=1 for pool in pools):
        raise ValueError("Need single-threaded runtime")
    results = {}
    for day in old.DAYS[3:]:
        train, held = data.day.lt(day), data.day.eq(day)
        for view, cols, col in (("count",old.COUNT,"aggregate_with_count"),("full",old.FULL,"order_aware")):
            train_x, held_x = x.loc[train,list(cols)],x.loc[held,list(cols)]
            prep = old.make_pipeline(old.SimpleImputer(strategy="median",keep_empty_features=True),old.StandardScaler())
            matrix=prep.fit_transform(train_x)
            test=prep.transform(held_x)
            subset = keys.get_level_values("day")==day
            archived = original.loc[subset,col].to_numpy()
            previous = saved.loc[subset,view].to_numpy()
            for order in ("native","C","F"):
                m = matrix if order=="native" else matrix.copy(order=order)
                model=old.LogisticRegression(C=1,max_iter=2000,solver="lbfgs").fit(m,y[train])
                prob=model.predict_proba(test)[:,1]
                w=model.coef_[0]
                scalar=expit([fsum(row*w)+model.intercept_[0] for row in test])
                results[f"{day}_{view}_{order}"]=dict(
                    training_sha=digest(m), coefficients=digest(np.r_[w,model.intercept_]),
                    layout="F" if m.flags.f_contiguous else "C", iterations=int(model.n_iter_[0]),
                    archive=compare(prob,archived,y[held]), saved=compare(prob,previous,y[held]),
                    scoring_delta=float(np.abs(prob-scalar).max()),prediction_sha=digest(prob))
    verify()
    return dict(generated=False,source=Path(__file__).with_name("design.md").read_text(encoding="utf8"),
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                pandas=pd.__version__,sklearn=old.sklearn.__version__,
                pools=[(p["internal_api"],p.get("architecture"),p["num_threads"],old.digest(Path(p["filepath"]))) for p in pools],
                results=results)


if __name__=="__main__":
    case=os.getenv("OPENBLAS_CORETYPE","default")
    if case not in ("default","Haswell","Sandybridge","Nehalem","Prescott"):
        raise ValueError("Unknown dispatch")
    report=run()
    with (OUT/(case+".json")).open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(case,[p[1] for p in report["pools"]],[(k,v["archive"]["max_delta"]) for k,v in report["results"].items() if "full_native" in k])

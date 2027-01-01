import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.special import expit
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import csv,warnings
warnings.simplefilter("error")

def subset(rng):
    ids=[]
    for s in range(4):
        for d in range(48):
            for side in range(2):
                n=12+int((s+d)%2==side)
                ids.extend(4800*s+100*d+2*rng.permutation(50)[:n]+side)
    return np.array(ids)

def world(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(19200,2))
    u=rng.random(len(x))
    arms=[np.arange(4800),subset(rng),np.arange(len(x))]
    frozen=[]
    for name,beta in [('Aligned',[[2,0]]*4),('Diversity',[[2,2]]+[[2,-2/3]]*3),('Adverse',[[2,0]]+[[-2,0]]*3)]:
        y=u<expit((x*np.repeat(beta,4800,axis=0)).sum(axis=1))
        models=[]
        for ids in arms:
            a=x[ids]
            center=a.mean(0)
            scale=a.std(0)
            model=LogisticRegression(C=1,solver="lbfgs",max_iter=2000)
            model.fit((a-center)/scale,y[ids],sample_weight=np.full(len(ids),4800/len(ids)))
            models.append((model,center,scale))
        frozen.append((name,models))
    target=rng.normal(size=(6000,2))
    truth=rng.random(6000)<expit(2*target[:,0])
    for name,models in frozen:
        losses=[]
        for model,center,scale in models:
            p=model.predict_proba((target-center)/scale)[:,1]
            losses.append(((p-truth)**2).reshape(60,100).mean(1).mean())
        yield seed,name,*losses

def main():
    import sys,json
    root=Path(__file__).resolve().parent
    if sys.argv[1:] not in ([],["--check"]):
        raise SystemExit("Expected no arguments or --check")
    rows=[r for seed in range(36000,36100) for r in world(seed)]
    result={}
    for name in ("Aligned","Diversity","Adverse"):
        a=np.array([r[2:] for r in rows if r[1]==name])
        assert a.shape==(100,3)
        contrasts=[]
        for i,j in [(0,1),(0,2),(1,2)]:
            diff=a[:,i]-a[:,j]
            m=diff.mean()
            h=t.ppf(.975,99)*diff.std(ddof=1)/10
            contrasts.append([m,m-h,m+h])
        result[name]=dict(scores=a.mean(0).tolist(),effects=contrasts)
    content="const worlds = "+json.dumps(result,allow_nan=False,indent=2)+";\n"
    files={"results.js":content,"worlds.csv":"seed,regime,single,matched,full\n"+"".join(",".join(map(str,r))+"\n" for r in rows)}
    for name,data in files.items():
        path=root/name
        if sys.argv[1:]:
            if path.read_text(encoding="utf8")!=data:
                raise SystemExit("Drift in "+name)
        else:
            path.write_text(data,encoding="utf8",newline="\n")
    print("Verified" if sys.argv[1:] else "Generated",len(rows),"fictional cases")

if __name__=="__main__":
    main()

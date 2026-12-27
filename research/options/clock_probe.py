"""Exploratory BTC chronological stress. Fit January, calibrate February, evaluate March."""
import hashlib, io, zipfile
import requests, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def tape(month):
    name=f'BTCUSDT-aggTrades-2024-{month:02d}-01.zip'
    url='https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/'+name
    data=requests.get(url,timeout=45)
    data.raise_for_status()
    checksum=requests.get(url+'.CHECKSUM',timeout=15)
    checksum.raise_for_status()
    assert hashlib.sha256(data.content).hexdigest()==checksum.text.split()[0]
    with zipfile.ZipFile(io.BytesIO(data.content)) as z:
        frame=pd.read_csv(z.open(name[:-3]+'csv'),header=None,usecols=[1,2,5],names=None)
    seconds=(frame[5]//1000)%86400
    assert frame[5].is_monotonic_increasing and seconds.is_monotonic_increasing
    grouped=frame.groupby(seconds)
    print(month,len(frame),len(grouped),flush=True)
    return grouped[1].last().reindex(range(86400)).to_numpy(),grouped[2].sum().reindex(range(86400),fill_value=0).to_numpy()

def rv(prices):
    logp=np.log(pd.Series(prices).ffill().to_numpy())
    changes=np.diff(logp,prepend=logp[0])*10000
    return np.nan_to_num(changes)**2

def design(day,burst,seed):
    price,qty=day
    drop=np.zeros(86400,bool)
    for i,start in enumerate(np.random.default_rng(seed).integers(0,61-burst,1440)):
        drop[i*60+start:i*60+start+burst]=True
    observed=rv(np.where(drop,np.nan,price))
    volume=np.cumsum(np.where(drop,0,qty))
    target=rv(price).reshape(-1,60).sum(1)
    X=[]
    for i in range(31,1440):
        t=i*60
        time=[np.log1p(observed[t-60*k:t].sum()/k) for k in (1,5,30)]
        typical=(volume[t-1]-volume[t-1801])/30
        extra=[]
        for k in (1,5):
            j=np.searchsorted(volume[:t],volume[t-1]-k*typical,side='right')
            extra.extend([np.log1p(observed[j:t].sum()/k),np.log1p(t-j)])
        X.append(time+extra)
    return np.array(X),np.log1p(target[31:])

if __name__=='__main__':
    days=[tape(i) for i in (1,2,3)]
    x,y=design(days[0],0,0)
    xc,yc=design(days[1],0,0)
    for width in (3,7):
        model=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(x[:,:width],y)
        residual=np.abs(yc-model.predict(xc[:,:width]))
        q=np.quantile(residual,.9,method='higher')
        for burst in [0,6,18]:
            xt,yt=design(days[2],burst,41)
            pred=model.predict(xt[:,:width])
            errors=np.abs(yt-pred)
            print(width,burst,'mae',errors.mean(),'coverage',np.mean(errors<=q),
                  'interval score',2*q+20*np.maximum(errors-q,0).mean(),
                  'persistence mae',np.abs(yt-xt[:,0]).mean())

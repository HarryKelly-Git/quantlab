"""Trusted simulator. Signals on the strategy's own bars, stops and profit targets on 1-minute bars."""
import numpy as np, numba as nb
D='/home/claude/sweep/data/'
mo,mh,ml,mc=[np.load(D+f'1m_{k}.npy') for k in ('open','high','low','close')]
DAY=1440; START=365*DAY  # 2018-01-01
@nb.njit(cache=True)
def sim(o,h,l,c,en,ex,tf,start,rt,rv,sl,trail,tpos,toff,tonly,use_exit,ponly,poff,ignroi,cost):
    n=len(o); eq=1.0; pos=False; qty=0.; ep=0.; t0=0; stop=0.; hi=0.; days=(n-start)//1440; E=np.empty(days+1); E[0]=1.; k=1
    trades=0; wins=0; held=0; f=(1-cost)*(1-cost)
    maxtr=400000; tr=np.empty((maxtr,3)); reasons=np.zeros(4,np.int64)
    for i in range(start,n):
        bar=i//tf
        if i%tf==0:
            e=en[bar-1]; x=ex[bar-1]
            if pos and use_exit and x and not e:
                pr=o[i]/ep*f-1
                if not(ponly and pr<=poff):
                    eq=qty*o[i]*(1-cost); pos=False
                    if trades<maxtr: tr[trades,0]=t0; tr[trades,1]=i; tr[trades,2]=pr
                    trades+=1; wins+=pr>0; reasons[0]+=1; held+=i-t0
            if not pos and e and not x and eq>1e-6:
                ep=o[i]; qty=eq*(1-cost)/ep; pos=True; t0=i; hi=ep; stop=ep*(1+sl)
        if pos:
            px=0.; why=0
            if l[i]<=stop: px=min(stop,o[i]); why=1
            else:
                el=(i-t0); r=1e9
                for j in range(len(rt)):
                    if el>=rt[j]: r=rv[j]
                if r<1e8 and not(ignroi and en[bar-1]):
                    tgt=ep*(1+r)/f
                    if h[i]>=tgt: px=max(tgt,o[i]); why=2
                if why==0 and trail:
                    if h[i]>hi: hi=h[i]
                    g=hi/ep-1; d=-sl; go=True
                    if tpos>0 and g>=toff: d=tpos
                    elif tonly and g<toff: go=False
                    if go:
                        s=hi*(1-d)
                        if s>stop:
                            stop=s
                            if c[i]<=stop: px=stop; why=3
            if why:
                pr=px/ep*f-1; eq=qty*px*(1-cost); pos=False
                if trades<maxtr: tr[trades,0]=t0; tr[trades,1]=i; tr[trades,2]=pr
                trades+=1; wins+=pr>0; reasons[why]+=1; held+=i-t0
        if (i+1)%1440==0 and k<=days:
            E[k]=qty*c[i]*(1-cost) if pos else eq; k+=1
    if pos:
        if trades<maxtr: tr[trades,0]=t0; tr[trades,1]=n-1; tr[trades,2]=c[n-1]/ep*f-1
        trades+=1; held+=n-1-t0
    return E,trades,wins,held/(n-start),tr[:min(trades,maxtr)],reasons
def run(en,ex,m,cost=.003,delay=0,data=None,start=START):
    o,h,l,c=data or (mo,mh,ml,mc)
    R=sorted((int(k),v) for k,v in m['roi'].items()) or [(10**9,1e9)]
    sl=m['stoploss']; sl=-0.99 if (sl is None or sl>=0 or sl<-0.99) else sl
    if delay: en=np.r_[np.zeros(delay,bool),en[:-delay]]; ex=np.r_[np.zeros(delay,bool),ex[:-delay]]
    return sim(o,h,l,c,en,ex,m['tf'],start,np.array([r[0] for r in R],float),np.array([r[1] for r in R],float),sl,m['trailing'],m['tpos'] or 0.,m['toff'] or 0.,m['tonly'],m['use_exit'],m['profit_only'],m['profit_off'] or 0.,m['ignore_roi'],cost)
def load(path):
    z=np.load(path,allow_pickle=False); n=int(z['n']); return np.unpackbits(z['en'],count=n).astype(bool),np.unpackbits(z['ex'],count=n).astype(bool)
# day index 0 = end of 2017
import pandas as pd
IDX=pd.date_range('2017-12-31','2024-12-31'); SPL=dict(TRAIN=('2018-01-01','2019-12-31'),VAL=('2020-01-01','2021-12-31'),OOS=('2022-01-01','2024-12-31'))
def stats(E):
    r=np.diff(E)/E[:-1]; d=IDX[1:]; out={}
    for k,(a,b) in {**SPL,'FULL':('2018-01-01','2024-12-31')}.items():
        m=(d>=a)&(d<=b); x=r[m]; g=np.cumprod(1+x); s=x.std(ddof=1); out[k]=dict(ret=float(g[-1]-1),cagr=float(max(g[-1],0)**(365/len(x))-1),sharpe=float(x.mean()/s*365**.5) if s>0 else 0.,dd=float((g/np.maximum.accumulate(np.r_[1,g])[1:]-1).min()))
    return out

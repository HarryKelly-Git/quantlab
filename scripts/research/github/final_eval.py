import json,numpy as np,pandas as pd,sim
d=tuple(np.load(f'data_final/1m_{k}.npy') for k in('open','high','low','close')); st=int((pd.Timestamp('2025-01-01')-pd.Timestamp('2017-01-01')).days)*1440
J=json.load(open('final_jobs.json')); out={}
def s(E):
    r=np.diff(E)/E[:-1]; return dict(total=float(E[-1]-1),sharpe=float(r.mean()/r.std(ddof=1)*365**.5),max_dd=float((E/np.maximum.accumulate(E)-1).min()))
def boot(E,n=4000,b=20):
    r=np.log(E[1:]/E[:-1]); T=len(r); rng=np.random.default_rng(3); m=[]
    for _ in range(n):
        ix=(rng.integers(0,T,T//b+1)[:,None]+np.arange(b)).ravel()[:T]%T; m.append(r[ix].mean()-r.mean())
    return float((1+sum(x>=r.mean() for x in m))/(n+1))
for j in J:
    m=json.load(open(f'run_final/{j[0]}.json')); en,ex=sim.load(f'run_final/{j[0]}.npz'); o,_=sim.load(f'run2/{j[0]}.npz'); print(m['cls'],'old signals unchanged',(en[:len(o)]==o).mean())
    E,n,_,h,_,_=sim.run(en,ex,m,data=d,start=st); out[m['cls']]=dict(**s(E),trades=int(n),in_market=round(h,3),p=boot(E))
b=np.ones(len(d[0])//60,bool); E=sim.run(b,~b,dict(roi={},stoploss=-.99,tf=60,trailing=False,tpos=None,toff=0,tonly=False,use_exit=True,profit_only=False,profit_off=0,ignore_roi=False),data=d,start=st)[0]; out['HOLD']=s(E)
json.dump(out,open('final_result.json','w'),indent=1); print(json.dumps(out,indent=1))

import json,pickle,numpy as np,sim,pandas as pd,os
G,H,HE=pickle.load(open('gated.pkl','rb')); P=('TRAIN','VAL','OOS')
out={}
f=lambda s:[round(s[p]['sharpe'],2) for p in P]+[round(s['FULL']['cagr'],3),round(s['FULL']['dd'],2)]
for _,r in G[G.b3].iterrows():
    m=json.load(open(f'run2/{r.id}.json')); en,ex=sim.load(f'run2/{r.id}.npz'); o={}
    for n,kw in {'base':{},'one bar late':dict(delay=1),'cost 0.60%':dict(cost=.006),'cost 0.10%':dict(cost=.001)}.items(): o[n]=f(sim.stats(sim.run(en,ex,m,**kw)[0]))
    E,n,_,_,tr,_=sim.run(en,ex,m); t=np.sort(tr[:,2])[::-1]; o['top3 share of log gain']=float(np.log1p(t[:3]).sum()/np.log1p(t).sum()); k=int(np.argmax(np.log1p(t)))
    o['without best 3 trades, total']=float(np.exp(np.log1p(t[3:]).sum())-1)
    rng=np.random.default_rng(1); sh=[]; 
    for _i in range(300):
        s=int(rng.integers(len(en)//10,len(en)*9//10)); sh.append(sim.stats(sim.run(np.roll(en,s),np.roll(ex,s),m)[0])['FULL']['sharpe'])
    o['p random timing']=(1+sum(x>=r.s_FULL for x in sh))/301
    out[r.cls]=o; print(r.cls,json.dumps(o,indent=0))
json.dump(out,open('robust.json','w'))
# ETH
L=lambda k:np.load(f'data_eth/4h_{k}.npy'); d=tuple(L(k) for k in('open','high','low','close')); T=pd.to_datetime(np.load('data_eth/4h_date.npy')); st=int((T<'2018-01-01').sum())
@__import__('numba').njit
def noop():pass
def eth(en,ex,m,cost=.003):
    # expand 4h bars to minutes is unnecessary: signals only, stops checked on 4h bars, stop before target
    o,h,l,c=d; en=en if m['tf']==240 else None
    q=0.;eq=1.;pos=False;out=[];R=sorted((int(k),v) for k,v in m['roi'].items()) or [(10**9,1e9)]; sl=m['stoploss'] if -.99<=m['stoploss']<0 else -.99
    for i in range(st,len(o)):
        if pos and m['use_exit'] and ex[i-1] and not en[i-1]: eq=q*o[i]*(1-cost);pos=False
        if not pos and en[i-1] and not ex[i-1]: ep=o[i];q=eq*(1-cost)/ep;pos=True;t0=i
        if pos:
            if l[i]<=ep*(1+sl): eq=q*min(ep*(1+sl),o[i])*(1-cost);pos=False
            else:
                r=[v for k,v in R if (i-t0)*240>=k]; tg=ep*(1+r[-1])/(1-cost)**2 if r else 1e18
                if h[i]>=tg: eq=q*max(tg,o[i])*(1-cost);pos=False
        if (i+1-st)%6==0: out.append(q*c[i]*(1-cost) if pos else eq)
    e=pd.Series(np.r_[1,out],index=pd.date_range('2017-12-31',periods=len(out)+1)); r=e.pct_change().dropna()
    return [round(float(r[a:b].mean()/r[a:b].std()*365**.5),2) for a,b in sim.SPL.values()]+[round(float(e.iloc[-1]**(365/len(r))-1),3),round(float((e/e.cummax()-1).min()),2)]
hold=np.ones(len(d[0]),bool); b=dict(roi={},stoploss=-.99,tf=240,use_exit=True); print('ETH hold',eth(hold,~hold,b)); H2=eth(hold,~hold,b); eo={}
for _,r in G[G.p3&(G.tf==240)].iterrows():
    p=f'run_eth/{r.id}'
    if not os.path.exists(p+'.npz'): print(r.cls,'no run');continue
    en,ex=sim.load(p+'.npz'); m=json.load(open(p+'.json')); x=eth(en,ex,m); eo[r.id]=[r.cls,x,all(a>h for a,h in zip(x[:3],H2[:3]))]; print(r.cls,x,eo[r.id][2], 'trailing' if m['trailing'] else '')
json.dump({'hold':H2,'rules':eo},open('eth.json','w'))

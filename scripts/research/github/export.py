"""Saved results for QuantLab: research/github/summary.json and strategies.csv."""
import json,pickle,sys,os,numpy as np,pandas as pd
D=pd.read_pickle('table.pkl'); G,H,HE=pickle.load(open('gated.pkl','rb')); st,ds=pickle.load(open('stats.pkl','rb')); P=('TRAIN','VAL','OOS')
rob=json.load(open('robust.json')); eth=json.load(open('eth.json')); K=D[D.status=='OK']; T=K[K.trades>=30]
tl={1:'1 minute',3:'3 minutes',5:'5 minutes',15:'15 minutes',30:'30 minutes',60:'1 hour',120:'2 hours',240:'4 hours',360:'6 hours',480:'8 hours',720:'12 hours',1440:'1 day'}
p3=lambda x:(x[['r_'+s for s in P]]>0).all(axis=1)
C=G  # traded and not caught looking ahead
bars=[dict(name=tl[int(t)],n=len(x),profitable=int(x.p3.sum()),beat_hold=int(x.b3.sum()),median_total=float(x.r_FULL.median())) for t,x in C.groupby('tf') if len(x)>=5]
old=C[(C.pushed<'2022-01-01')&(C.pushed!='')]; new=C[C.pushed>='2022-01-01']
won=lambda x:x[(x.r_TRAIN>0)&(x.r_VAL>0)]
best=[]; seen=set()
for _,r in C[C.p3].sort_values('worst',ascending=False).iterrows():
    key=(round(r.s_FULL,3),r.trades)
    if key in seen: continue
    seen.add(key); best.append(dict(name=r.cls,repo=r.repo,bar=tl[int(r.tf)],trades=int(r.trades),cagr={s:round(r['c_'+s],4) for s in (*P,'FULL')},sharpe={s:round(r['s_'+s],3) for s in (*P,'FULL')},max_dd=round(r.d_FULL,3),beat_hold=bool(r.b3),approx=bool(r.callbacks),dsr=round(ds.get(r.id,float('nan')),3)))
out=dict(data='Bitstamp BTC/USD 1-minute, 2018-2024, 0.30% cost a side',found=5450,downloaded=1491,skill_files=5198,strategies=1437,
 ran=len(K),timed_out=int((D.status=='TIMEOUT').sum()),could_not_run=int((~D.status.isin(['OK','TIMEOUT'])).sum()),traded=len(T),look_ahead=int((T.la=='LOOK-AHEAD').sum()),unproven=int((T.la=='UNPROVEN').sum()),
 clean=len(C),made_money=int((C.r_FULL>0).sum()),profitable=int(C.p3.sum()),beat_hold=int(C.b3.sum()),median_total=float(C.r_FULL.median()),median_total_low_cost=float(C.lr_FULL.median()),profitable_low_cost=int((C[['lr_'+s for s in P]]>0).all(axis=1).sum()),
 hold={s:dict(cagr=H[s]['cagr'],sharpe=H[s]['sharpe'],max_dd=H[s]['dd']) for s in H},bars=bars,best=best,**{k:st[k] for k in('spa_vs_hold','spa_vs_cash','N_trials','max_dsr','n_dsr95')},
 published_before_2022=dict(n=len(old),won_before=len(won(old)),still_won_after=int((won(old).r_OOS>0).sum()),beat_hold_after=int((won(old).s_OOS>H['OOS']['sharpe']).sum())),
 robustness=rob,ether=dict(hold=eth['hold'],tested=len(eth['rules']),beat_hold=sum(v[2] for v in eth['rules'].values()),profitable_every_period=sum(min(v[1][:3])>0 for v in eth['rules'].values())))
q='/home/claude/quantlab/research/github/'; fin=q+'final_check.json'
json.dump(out,open(q+'summary.json','w'),indent=1)
cols=['path','status','err','cls','tf','trades','held','la','r_TRAIN','r_VAL','r_OOS','r_FULL','s_TRAIN','s_VAL','s_OOS','s_FULL','d_FULL','lr_FULL','pushed']
D.sort_values('path')[cols].round(4).to_csv(q+'strategies.csv',index=False); print(json.dumps({k:v for k,v in out.items() if k not in('best','bars','robustness')},indent=0)); print(len(best))

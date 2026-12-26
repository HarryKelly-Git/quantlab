import sys,json,pickle,os,datetime,numpy as np,pandas as pd
from itertools import combinations
sys.path.insert(0,'/home/claude/quantlab/src')
from quantlab.alpha.mht import hansen_spa
from quantlab.validation.stats import deflated_sharpe,null_sharpe_variance
import sim
S=pickle.load(open('scored.pkl','rb')); J={j[0]:j for j in json.load(open('jobs.json'))}; REP=json.load(open('/home/claude/repos.json'))['repos']
hold=np.ones(70128,bool); base=dict(roi={},stoploss=-.99,tf=60,trailing=False,tpos=None,toff=0,tonly=False,use_exit=True,profit_only=False,profit_off=0,ignore_roi=False)
HE=sim.run(hold,~hold,base)[0]; H=sim.stats(HE); P=('TRAIN','VAL','OOS')
rows=[]
for k,(m,E) in S.items():
    r=dict(id=k,path=J[k][1],repo=J[k][1].split('/')[0].replace('__','/',1),status=m['status'],err=m.get('err',''))
    if m['status']=='OK':
        c=m['c30']; r.update(cls=m['cls'],tf=m['tf'],trades=c['trades'],win=c['win'],held=c['held'],callbacks=m['callbacks'],can_short=m['can_short'],n_short=m['n_short'])
        for s in (*P,'FULL'): r['r_'+s]=c[s]['ret'];r['s_'+s]=c[s]['sharpe'];r['c_'+s]=c[s]['cagr'];r['d_'+s]=c[s]['dd'];r['lr_'+s]=m['c10'][s]['ret']
        f=f'run2/{k}.la2.json'; r['la']=json.load(open(f)).get('lookahead',json.load(open(f))['status']) if os.path.exists(f) else 'NOT_CHECKED'
    r['pushed']=REP.get(r['repo'],{}).get('pushed','')[:10]
    rows.append(r)
D=pd.DataFrame(rows); D.to_pickle('table.pkl')
print(D.status.value_counts().to_dict()); K=D[D.status=='OK'].copy(); K['traded']=K.trades>=30
K['la_ok']=K.la.isin(['CLEAN','NOT_CHECKED'])
print('ok',len(K),'traded',K.traded.sum(),'la',K.la.value_counts().to_dict())
T=K[K.traded]; print('positive full',(T.r_FULL>0).sum(),'at 0.10%',(T.lr_FULL>0).sum(),'median full ret',T.r_FULL.median(),'median at .1',T.lr_FULL.median())
G=T[~T.la.isin(['LOOK-AHEAD'])].copy(); G['p3']=(G[['r_'+s for s in P]]>0).all(axis=1); G['b3']=G.p3&np.all([G['s_'+s]>H[s]['sharpe'] for s in P],axis=0); G['p3lo']=(G[['lr_'+s for s in P]]>0).all(axis=1)
print('clean',len(G),'gate2',G.p3.sum(),'gate3',G.b3.sum(),'gate2 at .1%',G.p3lo.sum())
print(T.groupby('tf').agg(n=('id','size'),med=('r_FULL','median'),pos=('r_FULL',lambda x:(x>0).sum())).to_string())
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
show=['cls','tf','trades','held','s_TRAIN','s_VAL','s_OOS','s_FULL','c_FULL','d_FULL','la','pushed','repo','callbacks']
G['worst']=G[['s_'+s for s in P]].min(axis=1)
print('HOLD',{s:round(H[s]['sharpe'],2) for s in H},round(H['FULL']['cagr'],3),round(H['FULL']['dd'],2))
print(G[G.p3].sort_values('worst',ascending=False)[show].head(40).round(2).to_string())
pickle.dump((G,H,HE),open('gated.pkl','wb'))
if len(sys.argv)>1:
    X=np.column_stack([np.diff(S[k][1].astype(float))/np.maximum(S[k][1][:-1].astype(float),1e-9) for k in G.id]); h=np.diff(HE)/HE[:-1]
    keep=X.std(axis=0)>0; X=X[:,keep]; ids=G.id[keep].tolist()
    a=hansen_spa(X-h[:,None],n_resamples=1000); b=hansen_spa(X,n_resamples=1000)
    sr=X.mean(0)/X.std(0,ddof=1); N=len(K)+360; v=null_sharpe_variance(len(h))
    best=np.argsort(-sr)[:15]; ds={ids[i]:deflated_sharpe(X[:,i],N,var_trials=v,periods_per_year=365).dsr for i in range(len(ids))}
    # probability of backtest overfitting, 8 blocks
    B=np.array_split(np.arange(len(h)),8); lo=[]
    for t in combinations(range(8),4):
        te=np.concatenate([B[i] for i in t]); tr=np.concatenate([B[i] for i in range(8) if i not in t]); q=lambda ix:X[ix].mean(0)/np.maximum(X[ix].std(0),1e-12)
        i=np.argmax(q(tr)); lo.append((q(te)<q(te)[i]).mean())
    out=dict(spa_vs_hold=a.p_value,spa_vs_cash=b.p_value,n_family=len(ids),N_trials=N,pbo=float(np.mean(np.array(lo)<.5)),median_oos_rank=float(np.median(lo)),max_dsr=max(ds.values()),n_dsr95=sum(x>.95 for x in ds.values()))
    print(out); pickle.dump((out,ds),open('stats.pkl','wb')); print(sorted(((round(x,3),k) for k,x in ds.items()),reverse=True)[:8])

"""Trusted: turn saved signals into equity curves and statistics."""
import json,glob,os,sys,pickle,numpy as np
from concurrent.futures import ProcessPoolExecutor
import sim
J={j[0]:j for j in json.load(open('jobs.json'))}
def one(k):
    try:
        m=json.load(open(f'run2/{k}.json'))
        if m['status']!='OK': return k,dict(status=m['status'],err=m.get('err','')),None
        en,ex=sim.load(f'run2/{k}.npz')
        if m['tf']==10080 or len(en)*m['tf']!=len(sim.mo): return k,dict(status='BAD_LENGTH'),None
        out=dict(m); 
        for nm,c in (('c30',.003),('c10',.001)):
            E,n,w,h,tr,rs=sim.run(en,ex,m,cost=c)
            out[nm]=dict(trades=int(n),win=w/max(n,1),held=float(h),reasons=[int(x) for x in rs],**sim.stats(E))
            if nm=='c30': keep=E.astype('f4')
        return k,out,keep
    except Exception as e: return k,dict(status='SCORE_ERROR',err=repr(e)),None
if __name__=='__main__':
    ks=[k for k in J if os.path.exists(f'run2/{k}.json')]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 2) as ex: R=list(ex.map(one,ks,chunksize=8))
    pickle.dump({k:(m,e) for k,m,e in R},open('scored.pkl','wb')); print(len(R))

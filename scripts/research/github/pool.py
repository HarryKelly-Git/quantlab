"""Fork server: loads the heavy libraries once, then one short-lived child per strategy."""
import json,sys,os,time,resource,signal,runpy,warnings,logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np, pandas as pd, scipy.stats, scipy.signal, talib.abstract, technical.indicators, technical.util, technical.qtpylib
import freqtrade.vendor.qtpylib.indicators, freqtrade.strategy, freqtrade.persistence, freqtrade.exchange
try: import pandas_ta
except Exception: pass
import freqtrade.strategy as _s, freqtrade.strategy.hyper as _h, freqtrade.strategy.parameters as _p
for _n in ('IntParameter','RealParameter','DecimalParameter','CategoricalParameter','BooleanParameter','NumericParameter','BaseParameter'):
    if hasattr(_p,_n) and not hasattr(_h,_n): setattr(_h,_n,getattr(_p,_n))
try:
    import cloudpickle, joblib.externals as _e
    if not hasattr(_e,'cloudpickle'): _e.cloudpickle=cloudpickle; sys.modules['joblib.externals.cloudpickle']=cloudpickle
except Exception: pass
jobs=json.load(open('/work/jobs.json')); N=int(sys.argv[1]); TO=int(sys.argv[2]); LIM=int(sys.argv[3])<<20; MODE=sys.argv[4]; X='.la2.json' if MODE=='la' else '.json'
live={}
def spawn(j):
    k,p,c,tf=j; o='/out/'+k; pid=os.fork()
    if pid: live[pid]=(time.time(),o); return
    os.setsid(); d=os.open('/dev/null',os.O_RDWR); [os.dup2(d,i) for i in (0,1,2)]
    resource.setrlimit(resource.RLIMIT_AS,(LIM,LIM)); resource.setrlimit(resource.RLIMIT_FSIZE,(200<<20,)*2); resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(TO,TO))
    sys.argv=['/work/worker.py','/repos/'+p,str(c),o,MODE]; sys.path[0]='/work'
    try: runpy.run_path('/work/worker.py',run_name='__main__')
    except BaseException: pass
    os._exit(1)
def reap(pid,s):
    t,o=live.pop(pid)
    try: os.killpg(pid,9)
    except ProcessLookupError: pass
    if not os.path.exists(o+X): json.dump({'status':s,'err':''},open(o+X,'w'))
todo=[j for j in jobs if not os.path.exists('/out/'+j[0]+X)][::-1]
while todo or live:
    while todo and len(live)<N: spawn(todo.pop())
    pid,st=os.waitpid(-1,os.WNOHANG)
    if pid in live: reap(pid,'TIMEOUT' if os.WIFSIGNALED(st) and os.WTERMSIG(st) in (24,9) else 'CRASH')
    elif not pid:
        for q,(t,o) in list(live.items()):
            if time.time()-t>TO*2.5: os.killpg(q,9)
        time.sleep(.02)

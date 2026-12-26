import pandas as pd, numpy as np, os, json
os.makedirs('/home/claude/sweep/data',exist_ok=True)
for tf in "1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d".split():
    d=pd.read_pickle(f'/home/claude/btcd/BTC_{tf}.pkl')
    assert d.date.max()<pd.Timestamp('2025-01-01',tz='UTC')
    for k in ["open","high","low","close","volume"]: np.save(f'data/{tf}_{k}.npy',d[k].to_numpy(float))
    np.save(f'data/{tf}_date.npy',d.date.dt.tz_convert('UTC').dt.tz_localize(None).to_numpy('datetime64[ns]'))
    print(tf,len(d),d.date.iloc[0],d.date.iloc[-1])
A=json.load(open('/home/claude/census.json')); f={}
for a in A:
    for x in a['ft']: f.setdefault(x[3],x)
json.dump([[k,x[0],x[1],x[2]] for k,x in f.items()],open('jobs.json','w')); print(len(f))

import json,sys,numpy as np,pandas as pd
A=pd.read_pickle('/home/claude/btcd/BTC_1m.pkl').set_index('date'); B=pd.read_pickle('/home/claude/btcd/SEALED_BTC_1m.pkl'); B=B.set_index('date') if 'date' in B else B
B=B[(B.index>=pd.Timestamp('2025-01-01',tz='UTC'))&(B.index<pd.Timestamp('2026-12-25',tz='UTC'))]
X=pd.concat([A[['open','high','low','close','volume']],B[['open','high','low','close','volume']]]); full=pd.date_range(X.index[0],X.index[-1],freq='min'); print('missing minutes',len(full)-len(X),X.index[-1])
X=X.reindex(full); X['close']=X.close.ffill(); X['volume']=X.volume.fillna(0)
for k in('open','high','low'): X[k]=X[k].fillna(X.close)
for tf,r in dict(zip("1m 5m 15m 30m 1h 2h 4h 8h 12h 1d".split(),"1min 5min 15min 30min 1h 2h 4h 8h 12h 1D".split())).items():
    d=X if tf=='1m' else X.resample(r).agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
    for k in d: np.save(f'data_final/{tf}_{k}.npy',d[k].to_numpy(float))
    np.save(f'data_final/{tf}_date.npy',d.index.tz_localize(None).to_numpy('datetime64[ns]'))
J=json.load(open('jobs.json')); json.dump([j for j in J if j[0] in('b3e948d59f87d16eb08b9e2af8dc767a','a00b021b7f9cb7156cb1d3e3e78a578b')],open('final_jobs.json','w'))

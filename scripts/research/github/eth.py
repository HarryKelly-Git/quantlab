import pandas as pd,numpy as np
d=pd.read_csv('/home/claude/cdata/ETHUSD_4H_dev.csv'); t=d.columns[0]; d[t]=pd.to_datetime(d[t],utc=True).dt.tz_localize(None); d=d.set_index(t).sort_index(); d=d[~d.index.duplicated()]
d=d[d.index<'2025-01-01']; full=pd.date_range(d.index[0].normalize()+pd.Timedelta(days=1),d.index[-1],freq='4h'); print(len(full)-len(d.reindex(full).dropna()),full[0],full[-1])
d=d.reindex(full); d['close']=d.close.ffill(); [d.__setitem__(k,d[k].fillna(d.close)) for k in('open','high','low')]; d['volume']=d.get('volume',pd.Series(0.,index=d.index)).fillna(0)
for tf,r in (('4h','4h'),('1d','1D')):
    x=d.resample(r).agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
    for k in x: np.save(f'data_eth/{tf}_{k}.npy',x[k].to_numpy(float))
    np.save(f'data_eth/{tf}_date.npy',x.index.to_numpy('datetime64[ns]'))

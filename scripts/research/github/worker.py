"""Runs INSIDE the sandbox. Loads one untrusted strategy, writes its signals as plain arrays. No simulation here."""
import sys, os, json, time, warnings, logging, importlib.util, inspect, types, resource
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
path, want, outp, mode = sys.argv[1:5]
if mode == "la": outp += ".la2"
import numpy as np, pandas as pd
for a, b in dict(NaN=np.nan, NAN=np.nan, Inf=np.inf, float=float, int=int, bool=bool, object=object).items():
    if a not in np.__dict__: setattr(np, a, b)
from datetime import timedelta
def fail(kind, e=""):
    json.dump({"status": kind, "err": str(e)[:300]}, open(outp + ".json", "w")); os._exit(0)
try:
    import freqtrade.vendor.qtpylib.indicators, talib.abstract
    from freqtrade.strategy.interface import IStrategy
    from freqtrade.enums import RunMode, CandleType
    from freqtrade.exchange import timeframe_to_minutes
except Exception as e: fail("ENV", repr(e))
TF = {1:"1m",3:"3m",5:"5m",15:"15m",30:"30m",60:"1h",120:"2h",240:"4h",360:"6h",480:"8h",720:"12h",1440:"1d"}
cache = {}
def load(tf):
    m = timeframe_to_minutes(tf)
    if m not in TF and m != 10080: raise KeyError("NO_TF " + str(tf))
    if m not in cache:
        if m == 10080:
            d = load("1d").set_index("date").resample("7D", origin=pd.Timestamp("2017-01-02", tz="UTC")).agg(dict(open="first",high="max",low="min",close="last",volume="sum")).reset_index()
        else:
            d = pd.DataFrame({k: np.load(f"/data/{TF[m]}_{k}.npy", mmap_mode="r") for k in ["date","open","high","low","close","volume"]})
            d["date"] = pd.to_datetime(d["date"].to_numpy(), utc=True)
        cache[m] = d
    return cache[m]
class OtherPair(Exception): pass
class DP:
    lo = None; hi = None; runmode = RunMode.BACKTEST; asked = set()
    def _g(self, pair, tf):
        p = str(pair).split(":")[0]; self.asked.add(f"{p}|{tf}")
        if p.split("/")[0] not in ("BTC", "XBT"): raise OtherPair("OTHER_PAIR " + p)
        d = load(tf); td = pd.Timedelta(minutes=timeframe_to_minutes(tf))
        if self.hi is not None: d = d[(d["date"] >= self.lo) & (d["date"] + td <= self.hi)]
        return d.reset_index(drop=True).copy()
    def get_pair_dataframe(self, pair, timeframe=None, candle_type=""): return self._g(pair, timeframe or strat.timeframe)
    historic_ohlcv = get_pair_dataframe
    def ohlcv(self, pair, timeframe=None, copy=True, candle_type=""): return self._g(pair, timeframe or strat.timeframe)
    def get_analyzed_dataframe(self, pair, timeframe): return pd.DataFrame(), pd.Timestamp(0, tz="UTC")
    def current_whitelist(self): return ["BTC/USDT"]
    @property
    def available_pairs(self): return [("BTC/USDT", strat.timeframe)]
    def market(self, p): return {"base": "BTC", "quote": "USDT"}
    def ticker(self, p): return {}
    def orderbook(self, p, n): return {"bids": [], "asks": []}
    def send_msg(self, *a, **k): pass
    def __getattr__(self, n): raise AttributeError("DP." + n)
sys.path.append(os.path.dirname(path)); os.chdir("/tmp")
try:
    spec = importlib.util.spec_from_file_location("untrusted_strategy", path); mod = importlib.util.module_from_spec(spec)
    sys.modules["untrusted_strategy"] = mod; spec.loader.exec_module(mod)
except BaseException as e: fail("IMPORT", repr(e))
cls = [c for _, c in inspect.getmembers(mod, inspect.isclass) if issubclass(c, IStrategy) and c is not IStrategy and c.__module__ == "untrusted_strategy"]
if not cls: fail("NO_CLASS")
stem = os.path.splitext(os.path.basename(path))[0]
pick = next((c for c in cls if c.__name__ == stem), None) or next((c for c in cls if c.__name__ == want), None) or cls[-1]
try:
    tf = getattr(pick, "timeframe", None) or getattr(pick, "ticker_interval", None)
    if not tf: fail("NO_TIMEFRAME")
    tf = str(tf); minutes = timeframe_to_minutes(tf); full = load(tf)
    cfg = {"stake_currency":"USDT","stake_amount":100,"dry_run":True,"max_open_trades":1,"runmode":RunMode.BACKTEST,"timeframe":tf,"trading_mode":"spot",
           "candle_type_def":CandleType.SPOT,"exchange":{"name":"binance","pair_whitelist":["BTC/USDT"],"pair_blacklist":[]},"user_data_dir":__import__("pathlib").Path("/tmp"),
           "unfilledtimeout":{},"entry_pricing":{},"exit_pricing":{},"process_only_new_candles":True,"dry_run_wallet":1000,"pairs":["BTC/USDT"]}
    strat = pick(cfg); strat.timeframe = tf; strat.dp = DP(); strat.config = cfg
    class W:
        def __getattr__(self, n): return lambda *a, **k: 1000.0
    strat.wallets = W()
    if hasattr(strat, "ft_load_params_from_file"):
        try: strat.ft_load_hyper_params(False)
        except Exception: pass
    try: strat.ft_bot_start()
    except Exception: pass
except BaseException as e: fail("INIT", repr(e))
meta = {"pair": "BTC/USDT"}
RETRY = False
def run(df):
    df = df.reset_index(drop=True).copy(); n = len(df); dates = df["date"]
    d = strat.advise_indicators(df, meta)
    if RETRY:
        for k in ('buy','sell','enter_long','exit_long','enter_short','exit_short'): d[k] = 0
        d['enter_tag'] = ''; d['buy_tag'] = ''; d['exit_tag'] = ''
    d = strat.advise_entry(d, meta); d = strat.advise_exit(d, meta)
    if len(d) != n: raise ValueError(f"LENGTH {len(d)} != {n}")
    def col(*names):
        for k in names:
            if k in d.columns:
                return (pd.to_numeric(d[k], errors="coerce").fillna(0).to_numpy() == 1)
        return np.zeros(n, bool)
    return col("enter_long", "buy"), col("exit_long", "sell"), col("enter_short"), d.shape[1]
t = time.time()
try: en, ex, sh, ncol = run(full) if mode == "sig" else (np.ones(99, bool), np.ones(99, bool), np.ones(99, bool), 0)
except KeyError as e0:
    try: RETRY = True; en, ex, sh, ncol = run(full)
    except BaseException as e: fail("OTHER_PAIR" if "OTHER_PAIR" in str(e) else "NO_TF" if "NO_TF" in str(e) else "RUN", repr(e0) + " then " + repr(e))
except BaseException as e: fail("OTHER_PAIR" if "OTHER_PAIR" in str(e) else "NO_TF" if "NO_TF" in str(e) else "RUN", repr(e))
t_full = time.time() - t
roi = {}
try: roi = {str(int(float(k))): float(v) for k, v in (strat.minimal_roi or {}).items() if v is not None}
except Exception: pass
g = lambda k, dv: getattr(strat, k, dv)
def num(v, dv):
    try: return float(v) if v is not None else dv
    except Exception: return dv
own = lambda n: any(n in c.__dict__ for c in pick.__mro__ if c is not IStrategy and not c.__module__.startswith("freqtrade"))
info = dict(status="OK", cls=pick.__name__, tf=minutes, roi=roi, stoploss=num(g("stoploss", -0.99), -0.99), trailing=bool(g("trailing_stop", False)),
    tpos=num(g("trailing_stop_positive", None), None), toff=num(g("trailing_stop_positive_offset", 0), 0.0), tonly=bool(g("trailing_only_offset_is_reached", False)),
    use_exit=bool(g("use_exit_signal", True)) and bool(g("use_sell_signal", True)), profit_only=bool(g("exit_profit_only", False) or g("sell_profit_only", False)),
    profit_off=num(g("exit_profit_offset", 0), 0.0), ignore_roi=bool(g("ignore_roi_if_entry_signal", False) or g("ignore_roi_if_buy_signal", False)),
    can_short=bool(g("can_short", False)), n_enter=int(en.sum()), n_exit=int(ex.sum()), n_short=int(sh.sum()), ncol=ncol, secs=round(t_full, 1),
    startup=int(g("startup_candle_count", 0) or 0), asked=sorted(DP.asked),
    callbacks=[c for c in ["custom_stoploss","custom_exit","custom_sell","adjust_trade_position","confirm_trade_entry","confirm_trade_exit","custom_entry_price","custom_exit_price","custom_roi"] if own(c)
               and not (c == "custom_stoploss" and not g("use_custom_stoploss", False)) and not (c == "adjust_trade_position" and not g("position_adjustment_enable", False))])
if mode == "sig":
    np.savez_compressed(outp + ".npz", en=np.packbits(en), ex=np.packbits(ex), n=len(en))
    json.dump(info, open(outp + ".json", "w")); os._exit(0)
# Look-ahead: for bars that really carried a signal, compare "data ends at this bar" with "data goes on".
try:
    z = np.load(sys.argv[3] + ".npz", allow_pickle=False); N = int(z["n"]); E = np.unpackbits(z["en"], count=N); X = np.unpackbits(z["ex"], count=N)
    W = 6000; first = int((full["date"] < pd.Timestamp("2018-01-01", tz="UTC")).sum()); td = pd.Timedelta(minutes=minutes)
    def pickn(a, m): a = np.flatnonzero(a[first:]) + first; return [int(a[i]) for i in np.unique(np.linspace(0, len(a) - 1, min(m, len(a))).astype(int))] if len(a) else []
    bars = [(b, 0) for b in pickn(E, 8)] + [(b, 1) for b in pickn(X, 3)]; bad = seen = 0; why = []
    for b, side in bars:
        s = max(0, b - W + 1); e = min(N, b + 1500); res = []
        for stop in (e, b + 1):
            win = full.iloc[s:stop]; DP.lo = win["date"].iloc[0]; DP.hi = win["date"].iloc[-1] + td
            try: res.append(run(win))
            except KeyError: RETRY = True; res.append(run(win))
        A, B = res; n = b + 1 - s; seen += int(A[side][n - 1])
        d = int((A[0][:n] != B[0]).sum() + (A[1][:n] != B[1]).sum()); bad += d > 0
        if d: why.append([b, side, d])
    info.update(lookahead="LOOK-AHEAD" if bad else "CLEAN" if seen else "UNPROVEN", la_bars=len(bars), la_seen=seen, la_bad=bad, la_why=why[:4])
except BaseException as e: info["lookahead"] = "CHECK_FAILED"; info["la_err"] = repr(e)[:200]
json.dump(info, open(outp + ".json", "w")); os._exit(0)

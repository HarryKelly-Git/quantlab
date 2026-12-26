"""Published ETF allocation rules with their published settings.

Every rule takes ``close``, dividend-adjusted closes (dates x ETFs), and returns target weights on the days it
decides; other days are NaN rows (keep holding). A row uses closes up to and including that day. Unallocated weight is
held in BIL. Monthly rules decide on trading day ``k`` of the month, which is known without seeing the future.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quantlab.crypto.signals import donchian_state

CASH = "BIL"
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
TWELVE = ["SPY", "QQQ", "IWM", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "HYG", "LQD", "TLT"]
CORE = ["SPY", "EFA", "EEM", "TLT", "GLD", "DBC", "VNQ"]
MONTH = 21


def decision_days(index: pd.DatetimeIndex, k: int = 1, months: int = 1) -> np.ndarray:
    """True on the k-th trading day of every month (or of every ``months``-th month)."""
    ym = index.year * 12 + index.month - 1
    nth = pd.Series(1, index=index).groupby(ym).cumsum().to_numpy()
    return (nth == k) & (ym % months == 0)


def _n(months: float, scale: float) -> int:
    return max(1, round(months * MONTH * scale))


def ret(close: pd.DataFrame, months: float, scale: float = 1.0) -> pd.DataFrame:
    return close / close.shift(_n(months, scale)) - 1.0


def mom_13612w(close, scale=1.0):
    return sum(w * ret(close, m, scale) for w, m in ((12, 1), (4, 3), (2, 6), (1, 12))) / 4.0


def mom_avg(close, months, scale=1.0):
    return sum(ret(close, m, scale) for m in months) / len(months)


def over_sma(close, months, scale=1.0):
    n = _n(months, scale)
    return close / close.rolling(n, min_periods=n).mean() - 1.0


def _blank(close):
    return pd.DataFrame(np.nan, index=close.index, columns=close.columns)


def _fixed(mix: dict[str, float], months: int = 1) -> Callable:
    def rule(close, *, k=1, scale=1.0):
        w = _blank(close)
        w.loc[decision_days(close.index, k, months)] = 0.0
        for a, x in mix.items():
            w.loc[decision_days(close.index, k, months), a] = x
        return w
    return rule


def _monthly(need: list[str], signals: Callable, pick: Callable) -> Callable:
    """A monthly rule from daily signals and a pick of {ETF: weight}. No decision until every input exists."""
    def rule(close, *, k=1, scale=1.0):
        sig = signals(close, scale)
        w = _blank(close)
        for d in close.index[decision_days(close.index, k)]:
            rows = {n: s.loc[d] for n, s in sig.items()}
            if any(r.isna().any() for r in rows.values()) or close.loc[d, need].isna().any():
                continue
            out = pick(**rows)
            w.loc[d] = 0.0
            for a, x in out.items():
                w.loc[d, a] += x
        return w
    return rule


def _add(out: dict, a: str, x: float) -> None:
    out[a] = out.get(a, 0.0) + x


def gtaa5_signals(c, s):
    return {"m": over_sma(c[["SPY", "EFA", "IEF", "VNQ", "DBC"]], 10, s)}


def gtaa5(m):
    return {a: 0.2 for a in m.index if m[a] > 0}


def sector_momentum_signals(c, s):
    return {"m": mom_avg(c[SECTORS], (1, 3, 6, 9, 12), s)}


def sector_momentum(m):
    return {a: 1 / 3 for a in m.nlargest(3).index}


def gem_signals(c, s):
    return {"m": ret(c[["SPY", "EFA", CASH]], 12, s)}


def gem(m):
    if m["SPY"] <= m[CASH]:
        return {"AGG": 1.0}
    return {"SPY" if m["SPY"] >= m["EFA"] else "EFA": 1.0}


def adm_signals(c, s):
    return {"m": mom_avg(c[["SPY", "EFA"]], (1, 3, 6), s)}


def adm(m):
    return {m.idxmax() if m.max() > 0 else "TLT": 1.0}


def vaa_g4_signals(c, s):
    return {"m": mom_13612w(c[["SPY", "EFA", "EEM", "AGG"]], s), "d": mom_13612w(c[["LQD", "IEF", "SHY"]], s)}


def vaa_g4(m, d):
    return {(m if (m > 0).all() else d).idxmax(): 1.0}


def paa2_signals(c, s):
    return {"m": over_sma(c[TWELVE], 12, s)}


def paa2(m):
    good, n = int((m > 0).sum()), len(m)
    safe = min(1.0, (n - good) / (n - 2 * n / 4))
    out = {"IEF": safe}
    top = m[m > 0].nlargest(6).index
    for a in top:
        _add(out, a, (1 - safe) / len(top))
    return out


def daa_g12_signals(c, s):
    return {"m": mom_13612w(c[TWELVE], s), "p": mom_13612w(c[["EEM", "AGG"]], s), "d": mom_13612w(c[["SHY", "IEF", "LQD"]], s)}


def daa_g12(m, p, d):
    safe = (p <= 0).sum() / 2
    out = {d.idxmax(): safe}
    for a in m.nlargest(6).index:
        _add(out, a, (1 - safe) / 6)
    return out


def haa_signals(c, s):
    k = (1, 3, 6, 12)
    return {"m": mom_avg(c[["SPY", "IWM", "EFA", "EEM", "VNQ", "DBC", "IEF", "TLT"]], k, s), "p": mom_avg(c[["TIP"]], k, s),
            "d": mom_avg(c[[CASH, "IEF"]], k, s)}


def haa(m, p, d):
    if p["TIP"] <= 0:
        return {d.idxmax(): 1.0}
    out: dict[str, float] = {}
    for a in m.nlargest(4).index:
        _add(out, a if m[a] > 0 else d.idxmax(), 0.25)
    return out


FAA7 = ["SPY", "EFA", "EEM", "SHY", "AGG", "DBC", "VNQ"]


def faa_signals(c, s):
    n, r = _n(4, s), c[FAA7].pct_change(fill_method=None)
    corr = pd.DataFrame({a: sum(r[a].rolling(n).corr(r[b]) for b in FAA7 if b != a) / (len(FAA7) - 1) for a in FAA7})
    return {"m": ret(c[FAA7], 4, s), "v": r.rolling(n).std(), "c": corr}


def faa(m, v, c):
    loss = m.rank(ascending=False) + 0.5 * v.rank() + 0.5 * c.rank()
    out: dict[str, float] = {}
    for a in loss.nsmallest(3).index:
        _add(out, a if m[a] > 0 else "SHY", 1 / 3)
    return out


def tsmom(close, *, k=1, scale=1.0):
    """12-month sign, inverse volatility, scaled to 10% volatility, never above 100% invested."""
    u = ["SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]
    m, r, w = ret(close[u], 12, scale), close[u].pct_change(fill_method=None), _blank(close)
    for i in np.flatnonzero(decision_days(close.index, k)):
        if m.iloc[i].isna().any():
            continue
        win = r.iloc[i - 62:i + 1]
        x = ((m.iloc[i] > 0) / win.std()).to_numpy()
        w.iloc[i] = 0.0
        if x.sum() > 0:
            x = x / x.sum()
            vol = float(np.sqrt(x @ win.cov().to_numpy() @ x * 252))
            w.loc[close.index[i], u] = x * min(1.0, 0.10 / vol)
    return w


def risk_parity(close, *, k=1, scale=1.0):
    u = ["SPY", "TLT", "GLD", "DBC", "IEF"]
    inv = 1 / close[u].pct_change(fill_method=None).rolling(max(20, round(63 * scale))).std()
    ok = decision_days(close.index, k) & inv.notna().all(axis=1).to_numpy()
    w = _blank(close)
    w.loc[ok] = 0.0
    w.loc[ok, u] = inv.div(inv.sum(axis=1), axis=0).loc[ok]
    return w


def spy_vol_target(close, *, k=1, scale=1.0):
    vol = close["SPY"].pct_change(fill_method=None).rolling(max(10, round(21 * scale))).std() * np.sqrt(252)
    ok = decision_days(close.index, k) & vol.notna().to_numpy()
    w = _blank(close)
    w.loc[ok] = 0.0
    w.loc[ok, "SPY"] = (0.12 / vol).clip(upper=1.0).loc[ok]
    return w


def donchian_etf(close, *, k=1, scale=1.0):
    """The crypto bot's rule (C1) on ETFs: look-backs of 5 to 360 days, 25% volatility target per fund. Daily."""
    from quantlab.crypto.signals import LOOKBACKS_DAYS, VOL_DAYS, VOL_TARGET
    c = close[CORE]
    share = sum(donchian_state(c, max(2, round(d * scale))) for d in LOOKBACKS_DAYS) / len(LOOKBACKS_DAYS)
    vol = c.pct_change(fill_method=None).rolling(VOL_DAYS, min_periods=VOL_DAYS).std() * np.sqrt(252)
    ok = c.shift(max(LOOKBACKS_DAYS)).notna().all(axis=1).to_numpy()
    w = _blank(close)
    w.loc[ok] = 0.0
    w.loc[ok, CORE] = (share * (VOL_TARGET / vol).clip(upper=1.0) / len(CORE)).loc[ok]
    return w


def _above_200(hold: str, watch: str) -> Callable:
    def rule(close, *, k=1, scale=1.0):
        n = round(200 * scale)
        avg = close[watch].rolling(n, min_periods=n).mean()
        ok = (avg.notna() & close[hold].notna()).to_numpy()
        w = _blank(close)
        w.loc[ok] = 0.0
        w.loc[ok, hold] = (close[watch] > avg).astype(float).loc[ok]
        return w
    return rule


def universal(close, *, k=1, scale=1.0):
    """SPY/TLT mix with the best return / volatility^2 over 72 days, in steps of 10%."""
    n, r, w = max(20, round(72 * scale)), close[["SPY", "TLT"]].pct_change(fill_method=None), _blank(close)
    mixes = np.linspace(0, 1, 11)
    for i in np.flatnonzero(decision_days(close.index, k)):
        win = r.iloc[max(0, i - n + 1):i + 1].to_numpy()
        if len(win) < n or np.isnan(win).any():
            continue
        p = win @ np.vstack([mixes, 1 - mixes])
        mean, vol = p.mean(axis=0) * 252, p.std(axis=0, ddof=1) * np.sqrt(252)
        x = mixes[int(np.argmax(mean / vol**2))]
        w.iloc[i] = 0.0
        w.loc[close.index[i], ["SPY", "TLT"]] = [x, 1 - x]
    return w


def _latched(enter: pd.DataFrame, leave: pd.DataFrame, ok: np.ndarray, close: pd.DataFrame) -> pd.DataFrame:
    state = pd.DataFrame(np.where(enter, 1.0, np.where(leave, 0.0, np.nan)), index=enter.index, columns=enter.columns).ffill().fillna(0.0)
    w = _blank(close)
    w.loc[ok] = 0.0
    w.loc[ok, list(enter.columns)] = (state / enter.shape[1]).loc[ok]
    return w


def rsi2(close, *, k=1, scale=1.0):
    c = close[["SPY", "QQQ"]]
    d = c.diff()
    up, dn = (x.ewm(alpha=0.5, adjust=False, min_periods=2).mean() for x in (d.clip(lower=0), -d.clip(upper=0)))
    rsi = 100 - 100 / (1 + up / dn.where(dn > 0, 1e-12))
    n = round(200 * scale)
    avg = c.rolling(n, min_periods=n).mean()
    return _latched((rsi < 10) & (c > avg), c > c.rolling(5).mean(), avg.notna().all(axis=1).to_numpy(), close)


def ibs(close, *, ibs_values: pd.DataFrame, k=1, scale=1.0):
    """Internal bar strength (close - low) / (high - low): buy a weak close, sell a strong one."""
    x = ibs_values[["SPY", "QQQ"]]
    return _latched(x < 0.2, x > 0.8, x.notna().all(axis=1).to_numpy(), close)


RULES: dict[str, tuple[str, Callable]] = {
    "E01": ("60/40", _fixed({"SPY": 0.6, "IEF": 0.4})),
    "E02": ("Permanent Portfolio", _fixed({"SPY": 0.25, "TLT": 0.25, "GLD": 0.25, CASH: 0.25})),
    "E03": ("All Weather", _fixed({"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075})),
    "E04": ("Faber GTAA-5", _monthly(["SPY"], gtaa5_signals, gtaa5)),
    "E05": ("Sector momentum", _monthly(SECTORS, sector_momentum_signals, sector_momentum)),
    "E06": ("Global Equity Momentum", _monthly(["AGG"], gem_signals, gem)),
    "E07": ("Accelerating Dual Momentum", _monthly(["TLT"], adm_signals, adm)),
    "E08": ("Vigilant (VAA-G4)", _monthly(["SPY"], vaa_g4_signals, vaa_g4)),
    "E09": ("Protective (PAA2)", _monthly(["IEF"], paa2_signals, paa2)),
    "E10": ("Defensive (DAA-G12)", _monthly(["SPY"], daa_g12_signals, daa_g12)),
    "E11": ("Hybrid (HAA)", _monthly(["SPY"], haa_signals, haa)),
    "E12": ("Flexible (FAA)", _monthly(["SPY"], faa_signals, faa)),
    "E13": ("Multi-asset trend", tsmom),
    "E14": ("Risk parity", risk_parity),
    "E15": ("SPY volatility target", spy_vol_target),
    "E16": ("Bot trend rule on ETFs", donchian_etf),
    "E17": ("2x S&P above 200-day", _above_200("SSO", "SPY")),
    "E18": ("3x S&P above 200-day", _above_200("UPRO", "SPY")),
    "E19": ("3x Nasdaq above 200-day", _above_200("TQQQ", "QQQ")),
    "E20": ("3x stocks and bonds", _fixed({"UPRO": 0.55, "TMF": 0.45}, months=3)),
    "E21": ("Universal Investment", universal),
    "E22": ("RSI(2) dips", rsi2),
    "E23": ("Internal bar strength", ibs),
}
BLEND = ("E04", "E08", "E11", "E13")

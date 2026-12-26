"""Part B: fourteen strategies taught in popular YouTube videos, coded from their transcripts.

Each function takes an OHLC frame and returns an ``engine.Rule`` built only from bars up to the signal bar.
Where a video leaves a step to the eye, ``READINGS`` states the single fixed reading that was coded; none was tuned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.crypto.engine import Rule

SWING = 10


# -- indicators (all causal) ------------------------------------------------------------------------------------
def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def rma(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    diff = c.diff()
    up, dn = rma(diff.clip(lower=0), n), rma((-diff).clip(lower=0), n)
    return 100.0 - 100.0 / (1.0 + up / dn.where(dn > 0))


def macd(c: pd.Series) -> tuple[pd.Series, pd.Series]:
    line = ema(c, 12) - ema(c, 26)
    return line, line.ewm(span=9, adjust=False, min_periods=9).mean()


def stoch(d: pd.DataFrame, n: int = 14, k: int = 3, dd: int = 3) -> tuple[pd.Series, pd.Series]:
    lo, hi = d.low.rolling(n, min_periods=n).min(), d.high.rolling(n, min_periods=n).max()
    kline = sma(100.0 * (d.close - lo) / (hi - lo).where(hi > lo), k)
    return kline, sma(kline, dd)


def cross_up(a: pd.Series, b) -> pd.Series:
    pb = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= pb)


def cross_dn(a: pd.Series, b) -> pd.Series:
    pb = b.shift(1) if isinstance(b, pd.Series) else b
    return (a < b) & (a.shift(1) >= pb)


def swing_low(d: pd.DataFrame, n: int = SWING) -> pd.Series:
    return d.low.rolling(n, min_periods=n).min()


def swing_high(d: pd.DataFrame, n: int = SWING) -> pd.Series:
    return d.high.rolling(n, min_periods=n).max()


def supertrend(d: pd.DataFrame, n: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series]:
    """(direction +1/-1, line). NaN until the ATR exists."""
    a, mid = atr(d, n).to_numpy(), ((d.high + d.low) / 2).to_numpy()
    c = d.close.to_numpy()
    dirn, line = np.full(len(c), np.nan), np.full(len(c), np.nan)
    up = dn = np.nan
    cur = 1
    for t in range(len(c)):
        if not np.isfinite(a[t]):
            continue
        u, lw = mid[t] + mult * a[t], mid[t] - mult * a[t]
        if np.isfinite(up):
            pc = c[t - 1]
            u = u if (u < up or pc > up) else up
            lw = lw if (lw > dn or pc < dn) else dn
            cur = -1 if (cur == 1 and c[t] < lw) else (1 if (cur == -1 and c[t] > u) else cur)
        up, dn = u, lw
        dirn[t], line[t] = cur, lw if cur == 1 else u
    return pd.Series(dirn, d.index), pd.Series(line, d.index)


def _b(x: pd.Series) -> np.ndarray:
    return x.fillna(False).to_numpy(dtype=bool)


def _f(x: pd.Series) -> np.ndarray:
    return x.to_numpy(dtype="float64")


# -- the fourteen rules -----------------------------------------------------------------------------------------
def y01_macd_200ma(d: pd.DataFrame) -> Rule:
    line, sig = macd(d.close)
    ma = sma(d.close, 200)
    return Rule(entry_l=_b(cross_up(line, sig) & (line < 0) & (d.close > ma)),
                entry_s=_b(cross_dn(line, sig) & (line > 0) & (d.close < ma)),
                stop_l=_f(ma), stop_s=_f(ma), target_r=1.5)


def _structure(h, low, o, c, start_dir: int):
    """Walk bars once for y02 (long side). A new high above the last swing high validates the lowest low since that
    high; the zone is the candle at that low. Returns entry flags, stop (zone bottom) and target (recent high)."""
    T = len(c)
    ent, stop, tgt = np.zeros(T, dtype=bool), np.full(T, np.nan), np.full(T, np.nan)
    ref_high = h[0]                     # highest high so far of the current leg
    pull_low, pull_i = np.inf, -1       # lowest low since that high
    valid_low = np.nan
    z_lo = z_hi = np.nan
    used = True
    for t in range(1, T):
        if np.isfinite(valid_low) and c[t] < valid_low:          # structure broken: no uptrend
            valid_low, z_lo, z_hi, used = np.nan, np.nan, np.nan, True
            ref_high, pull_low, pull_i = h[t], np.inf, -1
            continue
        if h[t] > ref_high:
            if pull_i >= 0 and t - pull_i >= 1 and c[t] > ref_high:
                valid_low, z_lo, z_hi, used = pull_low, low[pull_i], h[pull_i], False
            if c[t] > ref_high or pull_i < 0:
                ref_high, pull_low, pull_i = h[t], np.inf, -1
            continue
        if low[t] < pull_low:
            pull_low, pull_i = low[t], t
        if not used and low[t] <= z_hi and c[t] > z_lo:
            used = True
            risk, reward = c[t] - z_lo, ref_high - c[t]
            if risk > 0 and reward / risk >= 2.5:
                ent[t], stop[t], tgt[t] = True, z_lo, ref_high
    return ent, stop, tgt


def _hold_level(ent: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Carry the level of the latest entry signal forward, so it can be read on every later bar."""
    return pd.Series(np.where(ent, level, np.nan)).ffill().to_numpy()


def y02_structure_zones(d: pd.DataFrame) -> Rule:
    h, low, o, c = (_f(d[k]) for k in ("high", "low", "open", "close"))
    el, sl, tl = _structure(h, low, o, c, 1)
    es, ss, ts = _structure(-low, -h, -o, -c, -1)
    return Rule(entry_l=el, entry_s=es, stop_l=sl, stop_s=-ss, target_l=_hold_level(el, tl), target_s=_hold_level(es, -ts))


def y03_ema_9_15(d: pd.DataFrame) -> Rule:
    e9, e15, a = ema(d.close, 9), ema(d.close, 15), atr(d)
    slope = (e15 - e15.shift(5)) / a
    steep = np.tan(np.radians(30.0))
    top, bot = np.maximum(e9, e15), np.minimum(e9, e15)
    return Rule(entry_l=_b((e9 > e15) & (slope >= steep) & (d.low <= top) & (d.close > top) & (d.close > d.open)),
                entry_s=_b((e9 < e15) & (slope <= -steep) & (d.high >= bot) & (d.close < bot) & (d.close < d.open)),
                stop_l=_f(d.low), stop_s=_f(d.high), target_r=2.0)


def y04_ema_5(d: pd.DataFrame) -> Rule:
    e5 = ema(d.close, 5)
    above, below = (d.low > e5).shift(1, fill_value=False), (d.high < e5).shift(1, fill_value=False)
    ph, pl = d.high.shift(1), d.low.shift(1)
    return Rule(entry_l=_b(below & (d.close > ph)), entry_s=_b(above & (d.close < pl)),
                stop_l=_f(pd.concat([pl, d.low], axis=1).min(axis=1)), stop_s=_f(pd.concat([ph, d.high], axis=1).max(axis=1)),
                target_r=3.0)


def y05_bb_rsi(d: pd.DataFrame) -> Rule:
    mid, sd, r = sma(d.close, 30), d.close.rolling(30, min_periods=30).std(ddof=0), rsi(d.close, 13)
    width = 4 * sd / mid
    wide = width >= width.rolling(100, min_periods=100).quantile(0.25)
    return Rule(entry_l=_b((d.close < mid - 2 * sd) & (r < 25) & wide), entry_s=_b((d.close > mid + 2 * sd) & (r > 75) & wide),
                target_l=_f(mid), target_s=_f(mid))


def y06_ma_20_50(d: pd.DataFrame) -> Rule:
    f, s, a = sma(d.close, 20), sma(d.close, 50), atr(d)
    return Rule(entry_l=_b(cross_up(f, s)), entry_s=_b(cross_dn(f, s)), trail_l=_f(d.close - 3 * a), trail_s=_f(d.close + 3 * a))


def y07_stoch_rsi_macd(d: pd.DataFrame) -> Rule:
    k, dd = stoch(d)
    r, (line, sig) = rsi(d.close), macd(d.close)
    os_, ob = (k < 20) & (dd < 20), (k > 80) & (dd > 80)
    n = len(d)
    armed_l, armed_s = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    al = as_ = False
    osv, obv = _b(os_), _b(ob)
    for t in range(n):                       # oversold arms a buy until the stochastic becomes overbought
        al = True if osv[t] else (False if obv[t] else al)
        as_ = True if obv[t] else (False if osv[t] else as_)
        armed_l[t], armed_s[t] = al, as_
    return Rule(entry_l=armed_l & _b((r > 50) & cross_up(line, sig)), entry_s=armed_s & _b((r < 50) & cross_dn(line, sig)),
                stop_l=_f(swing_low(d)), stop_s=_f(swing_high(d)), target_r=1.5)


def y08_donchian_200ma(d: pd.DataFrame) -> Rule:
    hi, lo, ma = d.high.rolling(20, min_periods=20).max(), d.low.rolling(20, min_periods=20).min(), sma(d.close, 200)
    new_hi, new_lo = _b(hi > hi.shift(1)), _b(lo < lo.shift(1))
    n = len(d)
    first_hi, first_lo = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    last = 0
    for t in range(n):
        if new_hi[t]:
            first_hi[t], last = last == -1, 1
        elif new_lo[t]:
            first_lo[t], last = last == 1, -1
    return Rule(entry_l=first_hi & _b(d.close > ma), entry_s=first_lo & _b(d.close < ma), trail_l=_f(lo), trail_s=_f(hi))


def y09_supertrend_200ema(d: pd.DataFrame) -> Rule:
    dirn, line = supertrend(d)
    e200 = ema(d.close, 200)
    up, dn = (dirn == 1) & (dirn.shift(1) == -1), (dirn == -1) & (dirn.shift(1) == 1)
    return Rule(entry_l=_b(up & (d.close > e200)), entry_s=_b(dn & (d.close < e200)), exit_l=_b(dirn == -1), exit_s=_b(dirn == 1),
                trail_l=_f(line.where(dirn == 1)), trail_s=_f(line.where(dirn == -1)))


def y10_bb_reentry(d: pd.DataFrame) -> Rule:
    mid, sd = sma(d.close, 20), d.close.rolling(20, min_periods=20).std(ddof=0)
    lo, hi, m9 = mid - 2 * sd, mid + 2 * sd, sma(d.close, 9)
    return Rule(entry_l=_b((d.close > lo) & (d.close.shift(1) < lo.shift(1)) & (d.close < m9)),
                entry_s=_b((d.close < hi) & (d.close.shift(1) > hi.shift(1)) & (d.close > m9)),
                stop_l=_f(swing_low(d, 3)), stop_s=_f(swing_high(d, 3)), target_l=_f(m9), target_s=_f(m9))


def y11_ichimoku(d: pd.DataFrame) -> Rule:
    def mid(n):
        return (d.high.rolling(n, min_periods=n).max() + d.low.rolling(n, min_periods=n).min()) / 2
    conv, base = mid(9), mid(26)
    a_f, b_f = (conv + base) / 2, mid(52)                    # cloud drawn 26 bars ahead
    a, b = a_f.shift(26), b_f.shift(26)
    top, bot = np.maximum(a, b), np.minimum(a, b)
    ltop, lbot = top.shift(26), bot.shift(26)                # cloud under the lagging line, 26 bars back
    lng = (d.close > top) & (conv > base) & (a_f > b_f) & (d.close > ltop)
    sht = (d.close < bot) & (conv < base) & (a_f < b_f) & (d.close < lbot)
    return Rule(entry_l=_b(lng & ~lng.shift(1, fill_value=False)), entry_s=_b(sht & ~sht.shift(1, fill_value=False)),
                stop_l=_f(base), stop_s=_f(base), target_r=2.0)


def y12_hidden_divergence(d: pd.DataFrame) -> Rule:
    r, (k, dd), e200 = rsi(d.close), stoch(d), ema(d.close, 200)

    def lows(price: np.ndarray, osc: np.ndarray, sign: int) -> np.ndarray:
        """Bars where a confirmed pivot (2 bars each side) shows price higher-low with oscillator lower-low."""
        out = np.zeros(len(price), dtype=bool)
        p, q = sign * price, sign * osc
        prev = None
        for t in range(4, len(p)):
            i = t - 2
            if p[i] == np.min(p[t - 4:t + 1]) and np.isfinite(q[i]):
                if prev is not None and i - prev[0] <= 60:
                    out[t] = p[i] > prev[1] and q[i] < prev[2]
                prev = (i, p[i], q[i])
        return out

    def recent(x: np.ndarray, n: int = 5) -> np.ndarray:
        return pd.Series(x).rolling(n, min_periods=1).max().to_numpy() > 0
    dl, ds = lows(_f(d.low), _f(r), 1), lows(_f(d.high), _f(r), -1)
    return Rule(entry_l=recent(dl) & _b(cross_up(k, dd) & (d.close > e200)),
                entry_s=recent(ds) & _b(cross_dn(k, dd) & (d.close < e200)),
                stop_l=_f(swing_low(d)), stop_s=_f(swing_high(d)), target_r=2.0)


def y13_donchian_flip(d: pd.DataFrame) -> Rule:
    up = d.close.rolling(20, min_periods=20).max().shift(1)
    dn = d.close.rolling(20, min_periods=20).min().shift(1)
    lng, sht = _b(d.close > up), _b(d.close < dn)
    return Rule(entry_l=lng, entry_s=sht, exit_l=sht, exit_s=lng)


def y14_regime_20d(d: pd.DataFrame) -> Rule:
    r = d.close / d.close.shift(20) - 1
    bull, bear = _b(r > 0.05), _b(r < -0.05)
    return Rule(entry_l=bull, entry_s=bear, exit_l=~bull, exit_s=~bear)


RULES = {
    "Y01": (y01_macd_200ma, "MACD + 200-day average", "rf_EQvubKlk", "4.7M", "Stop at the 200-bar average, target 1.5R."),
    "Y02": (y02_structure_zones, "Market structure + demand zones", "e-QmGJU1XYc", "2.5M",
            "Zone = the candle at the validated low. First touch only, target the recent high, skip below 2.5:1."),
    "Y03": (y03_ema_9_15, "9/15 EMA scalping", "RMwUsnJB40c", "5.7M",
            "'30 degrees' = the 15 EMA moves at least 0.58 ATR in 5 bars. Rejection candle in trend, stop at its low, 2R."),
    "Y04": (y04_ema_5, "5 EMA reversal", "uu3zGIXaG8g", "4.7M", "Break confirmed by a close beyond the alert candle. 3R."),
    "Y05": (y05_bb_rsi, "Bollinger + RSI", "pCmJ8wsAS_w", "1.9M", "Narrow bands = lowest quarter of the last 100 widths. No stop is given."),
    "Y06": (y06_ma_20_50, "20/50 average crossover", "k_kSCjdf8D0", "1.8M", "Trailing stop 3 ATR(14) from the close."),
    "Y07": (y07_stoch_rsi_macd, "Stochastic + RSI + MACD", "hh3BKTFE1dc", "0.8M", "Swing stop = 10-bar extreme, 1.5R."),
    "Y08": (y08_donchian_200ma, "Donchian + 200-day average", "icYe2SS3-4M", "0.35M", "20 bars; stop trails the opposite band."),
    "Y09": (y09_supertrend_200ema, "Supertrend + 200 EMA", "GKNVmb82IfE", "0.32M", "Supertrend 10, 3; stop at its line."),
    "Y10": (y10_bb_reentry, "Bollinger re-entry", "ofiGdsNqTP4", "1.3M", "Stop at the 3-bar extreme, target the 9-bar average."),
    "Y11": (y11_ichimoku, "Ichimoku cloud", "8gWIykJgMNY", "0.35M", "Enter when all four conditions first agree. Stop at the base line, 2R."),
    "Y12": (y12_hidden_divergence, "RSI hidden divergence", "hAYul735zEc", "0.33M",
            "Pivots need 2 bars each side, up to 60 bars apart. Stochastic cross within 5 bars. 10-bar stop, 2R."),
    "Y13": (y13_donchian_flip, "Donchian breakout, always in", "NLBXgSmRBgU", "0.7M", "20-bar channel of closes."),
    "Y14": (y14_regime_20d, "20-bar trend state", "ZVMTeDBmSrI", "0.5M", "Bull above +5%, bear below -5%, else out."),
}

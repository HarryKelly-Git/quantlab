"""Part A target weights: C1 Donchian ensemble, C2 200-day average, C3 28-day momentum.

Every function maps closes (bars x columns) to a target weight in [0, 1] per column, using closes up to
and including that bar only. Columns are independent, so the same code scores one coin or 1,000 shuffles.
NaN closes (coin not listed yet) give weight 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACKS_DAYS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
VOL_DAYS = 90
VOL_TARGET = 0.25


def _bars(days: float, bars_per_day: float) -> int:
    return max(2, int(round(days * bars_per_day)))


def donchian_state(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """1.0 while long. Enter when the close is the highest close of ``lookback`` bars. Leave when the close is
    below the trailing stop = max(previous stop, midpoint of the highest and lowest close)."""
    c = close.to_numpy(dtype="float64")
    roll = close.rolling(lookback, min_periods=lookback)
    hi, lo = roll.max().to_numpy(), roll.min().to_numpy()
    mid = (hi + lo) / 2.0
    out = np.zeros_like(c)
    long = np.zeros(c.shape[1], dtype=bool)
    stop = np.full(c.shape[1], -np.inf)
    for t in range(c.shape[0]):
        ok = np.isfinite(mid[t])
        if not ok.any():
            continue
        m = np.where(ok, mid[t], -np.inf)
        stop = np.where(long, np.maximum(stop, m), m)
        long = np.where(long, c[t] >= stop, ok & (c[t] >= hi[t]))
        out[t] = long
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def annualised_vol(close: pd.DataFrame, bars_per_day: float, vol_days: int = VOL_DAYS) -> pd.DataFrame:
    n = _bars(vol_days, bars_per_day)
    return close.pct_change(fill_method=None).rolling(n, min_periods=n).std() * np.sqrt(365.0 * bars_per_day)


def c1_donchian_ensemble(close: pd.DataFrame, bars_per_day: float = 1.0, *, lookbacks=LOOKBACKS_DAYS,
                         vol_target: float = VOL_TARGET) -> pd.DataFrame:
    share = sum(donchian_state(close, _bars(d, bars_per_day)) for d in lookbacks) / len(lookbacks)
    size = (vol_target / annualised_vol(close, bars_per_day)).clip(upper=1.0)
    return (share * size).fillna(0.0)


def c2_ma200(close: pd.DataFrame, bars_per_day: float = 1.0) -> pd.DataFrame:
    n = _bars(200, bars_per_day)
    return (close > close.rolling(n, min_periods=n).mean()).astype("float64")


def c3_mom28(close: pd.DataFrame, bars_per_day: float = 1.0) -> pd.DataFrame:
    return (close / close.shift(_bars(28, bars_per_day)) - 1.0 > 0).astype("float64")


def hold(close: pd.DataFrame, bars_per_day: float = 1.0) -> pd.DataFrame:
    return close.notna().astype("float64")


RULES = {"C1": c1_donchian_ensemble, "C2": c2_ma200, "C3": c3_mom28}

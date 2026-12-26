"""Bars for the crypto study. The vendor files are not in the repo (licence); point ``QUANTLAB_CRYPTO_DATA`` at a
folder of ``<SYMBOL>_<BAR>_dev.csv`` files with date, open, high, low, close columns."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

HOLDOUT_START = pd.Timestamp("2025-01-01")
BARS_PER_DAY = {"4H": 6.0, "1D": 1.0, "1W": 1.0 / 7.0}


class HoldoutError(RuntimeError):
    pass


def folder() -> Path:
    p = os.environ.get("QUANTLAB_CRYPTO_DATA")
    if not p:
        raise RuntimeError("set QUANTLAB_CRYPTO_DATA to the folder with the bar files")
    return Path(p)


def read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()[["open", "high", "low", "close"]].astype("float64")
    if d.index.has_duplicates or (d <= 0).any().any():
        raise ValueError(f"{path.name}: duplicate dates or non-positive prices")
    return d


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    """Monday-to-Sunday bars labelled by their last day; an unfinished final week is dropped."""
    w = d.resample("W-SUN").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return w[w.index <= d.index[-1] + pd.Timedelta(days=2)]


def dev(symbol: str, bar: str) -> pd.DataFrame:
    """Development bars only. Refuses any file that reaches into the sealed holdout."""
    d = read(folder() / f"{symbol}_{'1D' if bar == '1W' else bar}_dev.csv")
    if d.index[-1] >= HOLDOUT_START:
        raise HoldoutError(f"{symbol} {bar}: development file contains sealed dates")
    return weekly(d) if bar == "1W" else d

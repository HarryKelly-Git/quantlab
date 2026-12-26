"""Shared pieces of the pre-registered crypto study (docs/CRYPTO-TREND-PREREG.md)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quantlab.crypto import engine, signals

COST = {"BTCUSD": 0.0030, "ETHUSD": 0.0030, "SPY": 0.0002, "GCUSD": 0.0003, "EURUSD": 0.0002}
CRYPTO_COST = 0.0030
PPY = 365
SPLITS = {"TRAIN": ("1900-01-01", "2019-12-31"), "VAL": ("2020-01-01", "2021-12-31"), "OOS": ("2022-01-01", "2024-12-31")}
TBILL = {"TRAIN": 0.014, "VAL": 0.002, "OOS": 0.040}
WARMUP_DAYS = 360


def pair(btc: pd.DataFrame, eth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Opens and closes of both coins on their common dates. A missing day is a missing row for both."""
    idx = btc.index.intersection(eth.index)
    return (pd.DataFrame({"BTC": btc.open, "ETH": eth.open}).loc[idx], pd.DataFrame({"BTC": btc.close, "ETH": eth.close}).loc[idx])


def daily(equity: pd.Series) -> pd.Series:
    """Equity marked on every calendar day (last known mark), so all bar sizes share one clock."""
    e = equity.copy()
    e.index = e.index.normalize()
    e = e[~e.index.duplicated(keep="last")]
    return e.reindex(pd.date_range(e.index[0], e.index[-1], freq="D")).ffill()


def stats(e: pd.Series) -> dict[str, Any]:
    """Return, risk and worst fall of a daily equity series. The first value is the starting point."""
    if len(e) and e.iloc[0] <= 0:
        return {"status": "WIPED_OUT", "days": int(len(e)), "total_return": -1.0, "cagr": -1.0}
    r = e.pct_change().iloc[1:].fillna(0.0)
    if len(r) < 60:
        return {"status": "INSUFFICIENT_SAMPLE", "days": int(len(r))}
    total, sd = float(e.iloc[-1] / e.iloc[0]), float(r.std(ddof=1))
    return {"days": int(len(r)), "total_return": total - 1, "cagr": total ** (PPY / len(r)) - 1 if total > 0 else -1.0,
            "vol": sd * math.sqrt(PPY), "sharpe": float(r.mean()) / sd * math.sqrt(PPY) if sd > 0 else 0.0,
            "max_drawdown": float((e / e.cummax() - 1).min())}


def by_split(e: pd.Series) -> dict[str, dict]:
    out = {"FULL": stats(e)}
    for k, (a, b) in SPLITS.items():
        before = e[e.index < pd.Timestamp(a)].iloc[-1:]
        out[k] = stats(pd.concat([before, e[a:b]]))
    return out


def run_portfolio(o: pd.DataFrame, c: pd.DataFrame, weight: pd.DataFrame, *, cost: float = CRYPTO_COST, delay: int = 1,
                  warmup: int = WARMUP_DAYS) -> tuple[pd.Series, engine.WeightRun]:
    """Equal share of equity per coin times its sleeve weight, scored after the warm-up bars."""
    tgt = (weight / c.shape[1]).iloc[warmup:]
    run = engine.run_weights(o.iloc[warmup:].to_numpy(), c.iloc[warmup:].to_numpy(), tgt.to_numpy(), cost, delay=delay)
    return pd.Series(run.equity[:, 0], index=c.index[warmup:]), run


def shuffle_test(o: pd.DataFrame, c: pd.DataFrame, rule, *, n: int = 1000, seed: int = 2026, warmup: int = WARMUP_DAYS,
                 cost: float = CRYPTO_COST) -> dict[str, Any]:
    """Shuffle whole days (both coins together), rebuild prices, rerun the rule. Keeps drift and volatility,
    destroys trends."""
    rng = np.random.default_rng(seed)
    pc = c.shift(1)
    go, gc = (o / pc).iloc[1:].to_numpy(), (c / pc).iloc[1:].to_numpy()
    T, A = gc.shape
    perm = np.stack([rng.permutation(T) for _ in range(n)], axis=1)                # days x scenarios
    P = np.empty((T + 1, A, n))
    P[0] = c.iloc[0].to_numpy()[:, None]
    P[1:] = P[0] * np.exp(np.cumsum(np.log(gc[perm]).transpose(0, 2, 1), axis=0))
    O = np.empty_like(P)
    O[0] = o.iloc[0].to_numpy()[:, None]
    O[1:] = P[:-1] * go[perm].transpose(0, 2, 1)
    w = rule(pd.DataFrame(P.reshape(T + 1, A * n), index=c.index)).to_numpy().reshape(T + 1, A, n) / A

    def sharpe(eq: np.ndarray) -> np.ndarray:
        r = eq[1:] / eq[:-1] - 1
        return r.mean(axis=0) / r.std(axis=0, ddof=1) * math.sqrt(PPY)
    null = np.nan_to_num(sharpe(engine.run_weights(O[warmup:], P[warmup:], w[warmup:], cost).equity), nan=0.0)
    obs = float(sharpe(run_portfolio(o, c, rule(c), cost=cost, warmup=warmup)[0].to_numpy()[:, None])[0])
    return {"observed_sharpe": obs, "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "p_value": float((np.sum(null >= obs) + 1) / (n + 1)), "n": n}


C1 = signals.c1_donchian_ensemble

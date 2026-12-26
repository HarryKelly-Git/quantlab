"""Portfolio accounting for the ETF rules: decide at a close, trade at the next close, let holdings drift between."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from .rules import CASH

COST = 0.0005


class Result(NamedTuple):
    equity: pd.Series
    turnover_per_year: float
    trades_per_year: float


def run(close: pd.DataFrame, target: pd.DataFrame, *, cost: float = COST, delay: int = 1, start: str | None = None) -> Result:
    """Equity curve. ``delay`` counts closes between the decision and the trade; it can never be below 1.

    A decision that needs a fund with no price yet is skipped. Before the first trade the money is in ``BIL``."""
    if delay < 1:
        raise ValueError("delay must be at least 1: a close cannot be traded with a signal from the same close")
    px, w = close.to_numpy(float), target.to_numpy(float).copy()
    cash = close.columns.get_loc(CASH)
    decided = ~np.isnan(w).all(axis=1)
    w = np.nan_to_num(w)
    if (w < -1e-12).any() or (w.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("weights must be long only and sum to at most 1")
    w[:, cash] += 1.0 - w.sum(axis=1)
    decided &= ~((w > 0) & np.isnan(px)).any(axis=1)
    i0 = int(close.index.searchsorted(pd.Timestamp(start))) if start else int(np.flatnonzero(~np.isnan(px[:, cash]))[0])
    rel = np.nan_to_num(px[1:] / px[:-1], nan=1.0)
    hold = np.zeros(px.shape[1])
    hold[cash] = 1.0
    past = np.flatnonzero(decided[:max(0, i0 - delay + 1)])
    if len(past):
        hold = w[past[-1]].copy()
    eq, turn, trades = np.empty(len(px) - i0), 0.0, 0
    eq[0] = 1.0
    for t in range(i0 + 1, len(px)):
        hold = hold * rel[t - 1]
        value = hold.sum()
        j = t - delay
        if decided[j]:
            want = w[j] * value
            moved = np.abs(want - hold)
            if moved.sum() > 1e-6 * value:
                fee = cost * moved.sum()
                turn += moved.sum() / value / 2
                trades += int((moved > 1e-4 * value).sum())
                hold = want * (1 - fee / value)
                value -= fee
        eq[t - i0] = value
    years = max((close.index[-1] - close.index[i0]).days / 365.25, 1e-9)
    return Result(pd.Series(eq, index=close.index[i0:]), turn / years, trades / years)

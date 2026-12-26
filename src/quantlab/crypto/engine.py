"""Two small backtest engines. Signal at a bar's close, fill at the next bar's open, costs on every fill.

``run_weights``: long-only, unlevered portfolio that follows target weights (Part A).
``run_trades``: one market, one position at a time, with stops and targets inside the bar (Part B).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REBALANCE_BAND = 0.05


def needs_trade(target, current, band: float = REBALANCE_BAND):
    """The one rebalance rule, shared by the backtest and the paper bot: trade when the target is zero and
    something is held, or when the target differs from the current weight by at least ``band`` of equity."""
    target, current = np.asarray(target, dtype="float64"), np.asarray(current, dtype="float64")
    return ((target <= 0) & (current > 0)) | (np.abs(target - current) >= band - 1e-12)


@dataclass
class WeightRun:
    equity: np.ndarray        # bars x scenarios, marked at the close
    weights: np.ndarray       # bars x assets x scenarios, at the close
    turnover: np.ndarray      # scenarios: total traded notional / equity
    trades: np.ndarray        # scenarios: number of fills


def run_weights(open_: np.ndarray, close: np.ndarray, target: np.ndarray, cost: float, *,
                band: float = REBALANCE_BAND, delay: int = 1) -> WeightRun:
    """Arrays are bars x assets x scenarios (a 2-D array is one scenario). ``target`` is a share of TOTAL equity
    decided at the close of its bar and filled at the open ``delay`` bars later."""
    if open_.ndim == 2:
        open_, close, target = open_[..., None], close[..., None], target[..., None]
    T, A, S = close.shape
    units, cash = np.zeros((A, S)), np.ones(S)
    eq, w = np.ones((T, S)), np.zeros((T, A, S))
    turnover, trades = np.zeros(S), np.zeros(S)
    for t in range(T):
        if t >= delay:
            px = np.where(np.isfinite(open_[t]), open_[t], 0.0)
            e = cash + (units * px).sum(axis=0)
            cur = units * px / e
            tgt = np.where(px > 0, target[t - delay], 0.0)
            diff = np.where(needs_trade(tgt, cur, band) & (px > 0), (tgt - cur) * e, 0.0)
            sell, buy = np.minimum(diff, 0.0), np.maximum(diff, 0.0)
            cash = cash - sell.sum(axis=0) * (1 - cost)
            want = buy.sum(axis=0) * (1 + cost)
            scale = np.where(want > cash, np.maximum(cash, 0.0) / np.where(want > 0, want, 1.0), 1.0)
            buy = buy * scale
            cash = cash - buy.sum(axis=0) * (1 + cost)
            d = sell + buy
            units = units + np.divide(d, px, out=np.zeros_like(d), where=px > 0)
            units = np.where(np.abs(units) < 1e-12, 0.0, units)
            turnover += np.abs(d).sum(axis=0) / e
            trades += (np.abs(d) > 0).sum(axis=0)
        cl = np.where(np.isfinite(close[t]), close[t], 0.0)
        eq[t] = cash + (units * cl).sum(axis=0)
        w[t] = units * cl / eq[t]
    return WeightRun(eq, w, turnover, trades)


@dataclass
class Rule:
    """Signals known at each bar's close. Prices are levels; NaN means "none".

    ``target_r``: profit target as a multiple of entry-to-stop risk. ``target_l/target_s``: a target LEVEL that is
    re-read each bar from the previous close. ``trail_l/trail_s``: a stop level re-read the same way that only tightens.
    """
    entry_l: np.ndarray
    entry_s: np.ndarray
    exit_l: np.ndarray | None = None
    exit_s: np.ndarray | None = None
    stop_l: np.ndarray | None = None
    stop_s: np.ndarray | None = None
    trail_l: np.ndarray | None = None
    trail_s: np.ndarray | None = None
    target_l: np.ndarray | None = None
    target_s: np.ndarray | None = None
    target_r: float | None = None


@dataclass
class TradeRun:
    equity: np.ndarray
    trades: list[dict]


def run_trades(o: np.ndarray, h: np.ndarray, low: np.ndarray, c: np.ndarray, rule: Rule, cost: float, *,
               allow_short: bool) -> TradeRun:
    """All equity in one position at a time, no leverage. The stop fills before the target; gaps fill at the open.
    A short that loses everything ends the run at zero. Short borrowing costs are not modelled."""
    T = len(c)
    nan = np.full(T, np.nan)
    no = np.zeros(T, dtype=bool)
    exit_l = no if rule.exit_l is None else rule.exit_l
    exit_s = no if rule.exit_s is None else rule.exit_s
    stop0 = {1: nan if rule.stop_l is None else rule.stop_l, -1: nan if rule.stop_s is None else rule.stop_s}
    trail = {1: nan if rule.trail_l is None else rule.trail_l, -1: nan if rule.trail_s is None else rule.trail_s}
    tgt_lv = {1: nan if rule.target_l is None else rule.target_l, -1: nan if rule.target_s is None else rule.target_s}
    fixed_target = rule.target_r is not None
    eq = np.ones(T)
    cash, side, base, entry, stop, target, t_in = 1.0, 0, 0.0, np.nan, np.nan, np.nan, 0
    trades: list[dict] = []

    def value(px: float) -> float:
        return base * (1 - cost + side * (px / entry - 1.0))

    def close_at(px: float, t: int, why: str) -> None:
        nonlocal cash, side
        cash = max(value(px) - base * cost * px / entry, 0.0)
        trades.append({"side": side, "t_in": t_in, "t_out": t, "ret": cash / base - 1.0, "why": why})
        side = 0

    for t in range(1, T):
        if side and ((side == 1 and exit_l[t - 1]) or (side == -1 and exit_s[t - 1])):
            close_at(o[t], t, "signal")
        new = False
        if not side and cash > 0:
            want = 1 if rule.entry_l[t - 1] else (-1 if allow_short and rule.entry_s[t - 1] else 0)
            if want:
                s0 = stop0[want][t - 1]
                if not np.isfinite(s0):
                    s0 = trail[want][t - 1]
                valid = not np.isfinite(s0) or want * (o[t] - s0) > 0        # already through the stop: no trade
                if valid:
                    side, base, entry, stop, t_in, new = want, cash, o[t], s0, t, True
                    target = entry + want * rule.target_r * abs(entry - s0) if fixed_target and np.isfinite(s0) else np.nan
        if side:
            tr = trail[side][t - 1]
            if np.isfinite(tr):
                stop = tr if not np.isfinite(stop) else (max(stop, tr) if side == 1 else min(stop, tr))
            lv = tgt_lv[side][t - 1]
            if np.isfinite(lv) and not fixed_target:
                target = lv
            hit_stop = np.isfinite(stop) and (low[t] <= stop if side == 1 else h[t] >= stop)
            hit_tgt = np.isfinite(target) and (h[t] >= target if side == 1 else low[t] <= target)
            if hit_stop:
                gap = side * (o[t] - stop) <= 0 and not new
                close_at(o[t] if gap else stop, t, "stop")
            elif hit_tgt:
                gap = side * (o[t] - target) >= 0
                close_at(o[t] if gap else target, t, "target")
        if side:
            eq[t] = max(value(c[t]), 0.0)
            if eq[t] <= 0:
                close_at(c[t], t, "ruin")
                cash = 0.0
        else:
            eq[t] = cash
    return TradeRun(eq, trades)

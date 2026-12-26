"""Larry Williams' published short-term rules on daily bars (PAPER research, see docs/WILLIAMS-PREREG.md).

Rules are fixed from his published versions; nothing here is fitted. Long only (Harry's broker cannot short).

Every signal on session i uses only data from sessions < i plus session i's open, and the fill is a stop
order at a known level, so the decision is point-in-time. Daily bars cannot show the order of the high and
the low inside a day, so ``optimistic=False`` (the default) assumes a same-day stop hit AFTER the entry.

Rules
  vb_close     buy stop at open + 0.5 x prior range; exit at the close (Williams' volatility breakout)
  vb_filtered  vb_close, only in the last 3 / first 3 sessions of a month and when the prior close is above
               its 20-session average (his "condition first, then the signal")
  vb_bailout   vb_close entry, protective stop at open - 0.5 x prior range, exit at the first profitable
               open ("bailout"), else at the stop, else at the close of the 10th session
  oops         open gaps below the prior low; buy stop at the prior low; exit at the close
  smash        prior session closed below the low before it ("smash day"); buy stop at the smash day's high,
               stop at its low, bailout exit at the first profitable open, else the 5th session's close
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RULES = ("vb_close", "vb_filtered", "vb_bailout", "oops", "smash")


@dataclass(frozen=True)
class Costs:
    per_side_bps: float = 3.0       # spread + fees on every fill
    stop_slip_bps: float = 3.0      # extra slippage on stop-order fills

    def scaled(self, k: float) -> "Costs":
        return Costs(self.per_side_bps * k, self.stop_slip_bps * k)


@dataclass(frozen=True)
class Trade:
    entry: pd.Timestamp
    exit: pd.Timestamp
    net_return: float


def _month_turn(idx: pd.DatetimeIndex) -> np.ndarray:
    m = idx.to_period("M")
    s = pd.Series(1, index=idx)
    first = s.groupby(m).cumcount().to_numpy()
    last = s.groupby(m).cumcount(ascending=False).to_numpy()
    # The last month in the data may be incomplete, so "last 3 sessions" is unknown there. Never guess it.
    known_last = m != m[-1]
    return (first < 3) | ((last < 3) & known_last)


def run_rule(bars: pd.DataFrame, rule: str, costs: Costs = Costs(), optimistic: bool = False):
    """Simulate one rule. ``bars`` needs open/high/low/close (adjusted) on a DatetimeIndex.

    Returns (trades, daily) where ``daily`` is the strategy's net return per session (0 when flat)."""
    if rule not in RULES:
        raise ValueError(rule)
    c, s = costs.per_side_bps / 1e4, costs.stop_slip_bps / 1e4
    o, h, l, cl = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    rng = h - l
    idx = bars.index
    n = len(bars)
    sma20 = pd.Series(cl).rolling(20).mean().to_numpy()
    turn = _month_turn(idx) if rule == "vb_filtered" else None
    daily = np.zeros(n)
    trades: list[Trade] = []

    def hold(i: int, entry: float, stop: float, max_hold: int) -> int:
        """Bailout management from the close of entry session i. Books daily returns; returns exit index."""
        prev = cl[i]
        daily[i] += cl[i] / entry - 1
        j = i
        while True:
            j += 1
            if j >= n:                                  # data ends: mark to the last close
                j = n - 1
                exitp = cl[j] * (1 - c)
                daily[j] += exitp / cl[j] - 1
                break
            if o[j] <= stop or o[j] > entry:            # gap through the stop, or first profitable open
                exitp = o[j] * (1 - c)
            elif l[j] <= stop:
                exitp = stop * (1 - c - s)
            elif j - i >= max_hold:
                exitp = cl[j] * (1 - c)
            else:
                daily[j] += cl[j] / prev - 1
                prev = cl[j]
                continue
            daily[j] += exitp / prev - 1
            break
        trades.append(Trade(idx[i], idx[j], exitp / entry - 1))
        return j

    i = 2
    while i < n:
        if rule in ("vb_close", "vb_filtered", "vb_bailout"):
            trig = o[i] + 0.5 * rng[i - 1]
            ok = h[i] >= trig
            if rule == "vb_filtered":
                ok = ok and bool(turn[i]) and cl[i - 1] > sma20[i - 1]
            if not ok:
                i += 1
                continue
            entry = max(o[i], trig) * (1 + s + c)
            if rule == "vb_bailout":
                stop = trig - 1.0 * rng[i - 1]
                if l[i] <= stop and not optimistic:
                    r = stop * (1 - c - s) / entry - 1
                    daily[i] += r
                    trades.append(Trade(idx[i], idx[i], r))
                    i += 1
                else:
                    i = hold(i, entry, stop, 10) + 1
                continue
            r = cl[i] * (1 - c) / entry - 1
            daily[i] += r
            trades.append(Trade(idx[i], idx[i], r))
            i += 1
        elif rule == "oops":
            if o[i] < l[i - 1] and h[i] >= l[i - 1]:
                r = cl[i] * (1 - c) / (l[i - 1] * (1 + s + c)) - 1
                daily[i] += r
                trades.append(Trade(idx[i], idx[i], r))
            i += 1
        else:  # smash
            if cl[i - 1] < l[i - 2] and h[i] >= h[i - 1]:
                entry = max(o[i], h[i - 1]) * (1 + s + c)
                stop = l[i - 1]
                if l[i] <= stop and not optimistic:
                    r = stop * (1 - c - s) / entry - 1
                    daily[i] += r
                    trades.append(Trade(idx[i], idx[i], r))
                    i += 1
                else:
                    i = hold(i, entry, stop, 5) + 1
            else:
                i += 1
    return trades, pd.Series(daily, index=idx)


def summarize(daily: pd.Series, trades: list[Trade] | None, start: str, end: str) -> dict:
    r = daily.loc[start:end]
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    out = {
        "start": str(r.index[0].date()), "end": str(r.index[-1].date()),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "max_drawdown": float((eq / eq.cummax() - 1).min()),
        "sharpe_rf0": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
    }
    if trades is not None:
        t = np.array([x.net_return for x in trades if pd.Timestamp(start) <= x.entry <= pd.Timestamp(end)])
        out.update({
            "trades": int(len(t)),
            "win_rate": float((t > 0).mean()) if len(t) else float("nan"),
            "avg_trade": float(t.mean()) if len(t) else float("nan"),
            "t_stat": float(t.mean() / t.std(ddof=1) * np.sqrt(len(t))) if len(t) > 2 else float("nan"),
            "days_in_market": float((r != 0).mean()),
        })
    return out

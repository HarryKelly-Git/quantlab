"""Development run of the pre-registered crypto study: Part A, robustness and Part B. Never touches 2025+.

    QUANTLAB_CRYPTO_DATA=<folder> python scripts/research/crypto/run_dev.py
"""
from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.alpha.mht import effective_trials, hansen_spa
from quantlab.crypto import data, engine, signals, study, youtube
from quantlab.validation.stats import deflated_sharpe, holm

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "crypto"
trials: dict[str, pd.Series] = {}


def record(name: str, equity: pd.Series) -> dict:
    e = study.daily(equity)
    assert name not in trials
    trials[name] = e.pct_change().iloc[1:].fillna(0.0)      # 0/0 after a wiped-out short: flat
    return study.by_split(e)


def curve(equity: pd.Series) -> list:
    e = study.daily(equity).resample("W-SUN").last()
    return [[str(d.date()), round(float(v), 4)] for d, v in e.items()]


def main() -> None:
    btc, eth = data.dev("BTCUSD", "1D"), data.dev("ETHUSD", "1D")
    o, c = study.pair(btc, eth)
    res: dict = {"commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip(),
                 "window": [str(c.index[study.WARMUP_DAYS].date()), str(c.index[-1].date())]}
    curves, res["part_a"] = {}, {}
    years = (len(c) - study.WARMUP_DAYS) / 365
    for k, rule in signals.RULES.items():
        e, run = study.run_portfolio(o, c, rule(c))
        res["part_a"][k] = {"splits": record(k, e), "trades_per_year": float(run.trades[0] / years),
                            "turnover_per_year": float(run.turnover[0] / years), "avg_invested": float(run.weights.sum(axis=1).mean())}
        res["part_a"][k]["timing"] = study.shuffle_test(o, c, rule)
        curves[k] = curve(e)
    e, _ = study.run_portfolio(o, c, signals.hold(c))
    hold = study.by_split(study.daily(e))
    res["benchmark"], curves["HOLD"] = hold, curve(e)
    cl = c.iloc[study.WARMUP_DAYS:]
    res["benchmark_never_rebalanced"] = study.by_split(study.daily((cl / cl.iloc[0]).mean(axis=1)))
    _, adj = holm([res["part_a"][k]["timing"]["p_value"] for k in signals.RULES])
    for k, p in zip(signals.RULES, adj):
        res["part_a"][k]["timing"]["p_holm"] = float(p)

    rb: dict = {}
    C1 = study.C1
    for name, kw, rule in [("one day late", {"delay": 2}, C1), ("double costs", {"cost": 0.006}, C1),
                           ("vol target 15%", {}, partial(C1, vol_target=0.15)), ("vol target 40%", {}, partial(C1, vol_target=0.40)),
                           *[(f"only the {d}-day lookback", {}, partial(C1, lookbacks=(d,))) for d in signals.LOOKBACKS_DAYS]]:
        rb[name] = record(f"C1 {name}", study.run_portfolio(o, c, rule(c), **kw)[0])
    for bar in ("4H", "1W"):
        bo, bc = study.pair(data.dev("BTCUSD", bar), data.dev("ETHUSD", bar))
        bpd = data.BARS_PER_DAY[bar]
        rb[f"{bar} bars"] = record(f"C1 {bar}", study.run_portfolio(bo, bc, C1(bc, bpd), warmup=int(round(360 * bpd)))[0])
    for s in ("LTCUSD", "XRPUSD", "BCHUSD", "LINKUSD", "DOGEUSD", "SOLUSD"):
        d = data.dev(s, "1D")
        rb[s] = record(f"C1 {s}", study.run_portfolio(d[["open"]], d[["close"]], C1(d[["close"]]))[0])
        rb[s]["hold"] = study.by_split(study.daily(study.run_portfolio(d[["open"]], d[["close"]], signals.hold(d[["close"]]))[0]))
    r = trials["C1"]
    for q in (0.01, 0.05):
        x = r.where(r < r.quantile(1 - q), 0.0)
        rb[f"best {q:.0%} of days removed"] = study.by_split((1 + x).cumprod())
    res["robustness"] = rb

    rows = []
    for sym, bars in {"BTCUSD": ("4H", "1D", "1W"), "ETHUSD": ("4H", "1D", "1W"), "SPY": ("1D", "1W"), "GCUSD": ("1D", "1W"), "EURUSD": ("1D", "1W")}.items():
        for bar in bars:
            d = data.dev(sym, bar)
            a = {k: d[k].to_numpy() for k in d}
            bh = study.by_split(study.daily(d.close.iloc[250:]))
            for k, (fn, title, *_r) in youtube.RULES.items():
                rule = fn(d)
                for f in ("entry_l", "entry_s"):
                    x = getattr(rule, f).copy()
                    x[:249] = False
                    setattr(rule, f, x)
                for short in (False, True):
                    run = engine.run_trades(a["open"], a["high"], a["low"], a["close"], rule, study.COST[sym], allow_short=short)
                    e = pd.Series(run.equity, d.index).iloc[250:]
                    sp = record(f"{k} {sym} {bar} {'LS' if short else 'L'}", e)
                    rets = np.array([t["ret"] for t in run.trades]) if run.trades else np.array([])
                    rows.append({"rule": k, "title": title, "market": sym, "bar": bar, "side": "long/short" if short else "long only",
                                 "trades": len(rets), "win_rate": float((rets > 0).mean()) if len(rets) else None,
                                 "splits": sp, "hold": bh,
                                 "profitable": bool(len(rets) and all(sp[s].get("total_return", -1) > 0 for s in study.SPLITS))})
    res["part_b"] = rows

    keys = [k for k in trials if k.startswith("Y")]
    eq = pd.DataFrame({k: (1 + trials[k]).cumprod() for k in keys}).dropna()
    eq = eq[eq.index.isin(data.dev("SPY", "1D").index)]
    X = eq.pct_change().iloc[1:].fillna(0.0)
    res["part_b_family"] = {"configs": len(keys), "window": [str(X.index[0].date()), str(X.index[-1].date())],
                            "spa": hansen_spa(X, n_resamples=1000).to_dict(), "effective": effective_trials(X)}
    sh = [float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) > 0 else 0.0 for x in trials.values()]
    res["configurations"] = len(trials)
    for k in signals.RULES:
        a = res["part_a"][k]
        ds = deflated_sharpe(trials[k], len(trials), trial_sharpes=sh, periods_per_year=365)
        a["deflated_sharpe_prob"], a["sharpe_hurdle"] = float(ds.dsr), float(ds.sr0 * np.sqrt(365))
        sp = a["splits"]
        above = all(sp[s]["cagr"] > study.TBILL[s] for s in study.SPLITS)
        sig = a["timing"]["p_holm"] < 0.05 and ds.dsr > 0.95
        better = all(sp[s]["sharpe"] > hold[s]["sharpe"] and sp[s]["max_drawdown"] > hold[s]["max_drawdown"] for s in study.SPLITS)
        a["checks"] = {"above_tbills_every_period": above, "timing_p_below_5pct": a["timing"]["p_holm"] < 0.05,
                       "deflated_sharpe_above_95pct": bool(ds.dsr > 0.95), "beats_holding_every_period": better}
        a["verdict"] = ("BETTER THAN HOLDING" if better else "PROFITABLE") if above and sig else ("PROMISING" if above else "FAILS")
    (OUT / "dev_results.json").write_text(json.dumps(res, indent=1))
    (OUT / "dev_curves.json").write_text(json.dumps(curves))


if __name__ == "__main__":
    main()

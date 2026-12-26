"""Part E of docs/GITHUB-STRATEGIES-PREREG.md. Usage: run_study.py PRICE_DIR (one CSV per ETF: date,open,high,low,close,adj)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.allocation import engine, rules
from quantlab.validation.stats import (
    deflated_sharpe,
    holm,
    null_sharpe_variance,
    stationary_bootstrap_indices,
)

START = "2008-06-30"
SPLITS = {"TRAIN": ("2008-07-01", "2013-12-31"), "VAL": ("2014-01-01", "2018-12-31"), "OOS": ("2019-01-01", "2024-12-31")}
OUT = Path(__file__).resolve().parents[3] / "research" / "allocation" / "results.json"


def load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = {p.stem: pd.read_csv(p, index_col=0, parse_dates=True) for p in sorted(folder.glob("*.csv"))}
    close = pd.DataFrame({k: d["adj"] for k, d in raw.items()})
    if close.index.max() >= pd.Timestamp("2025-01-01"):
        raise SystemExit("prices reach into the sealed 2025+ period")
    ibs = pd.DataFrame({k: (d["close"] - d["low"]) / (d["high"] - d["low"]).where(d["high"] > d["low"]) for k, d in raw.items()})
    return close, ibs.reindex(close.index)


def summary(eq: pd.Series, cash: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    x = r - cash.reindex(r.index)
    out = {}
    for name, (a, b) in {**SPLITS, "FULL": (SPLITS["TRAIN"][0], SPLITS["OOS"][1])}.items():
        s, e = r[a:b], x[a:b]
        if len(s) < 60:
            continue
        g = (1 + s).cumprod()
        out[name] = {"cagr": float(g.iloc[-1] ** (252 / len(s)) - 1), "excess": float((1 + e).prod() ** (252 / len(s)) - 1),
                     "sharpe": float(e.mean() / e.std() * 252**0.5) if e.std() > 0 else 0.0, "vol": float(s.std() * 252**0.5),
                     "max_dd": float((g / np.maximum(g.cummax(), 1) - 1).min()), "days": len(s)}
    three = eq / eq.shift(756) - 1
    out["worst_3y"] = float(three.min())
    return out


def main() -> None:
    close, ibs = load(Path(sys.argv[1]))
    cash = close["BIL"].pct_change()

    def weights(rid, k=1, scale=1.0):
        if rid == "SPY":
            return rules._fixed({"SPY": 1.0})(close, k=k)
        if rid == "E24":
            return sum(rules.RULES[x][1](close, k=k, scale=scale) for x in rules.BLEND) / len(rules.BLEND)
        extra = {"ibs_values": ibs} if rid == "E23" else {}
        return rules.RULES[rid][1](close, k=k, scale=scale, **extra)

    ids = [*rules.RULES, "E24"]
    names = {**{k: v[0] for k, v in rules.RULES.items()}, "E24": "Blend of four", "SPY": "S&P 500 (hold)"}
    base, res, trial_sr = {}, {}, []
    monthly = {"E01", "E02", "E03", *[f"E{i:02d}" for i in range(4, 16)], "E20", "E21", "E24"}
    fixed = {"E01", "E02", "E03", "E20"}
    for rid in [*ids, "SPY"]:
        w = weights(rid)
        run = engine.run(close, w, start=START)
        eq = run.equity
        first = close.index[(w.notna().all(axis=1) & ~((w > 0) & close.isna()).any(axis=1)).to_numpy()][0]
        eq = eq[eq.index >= first]
        base[rid] = eq
        res[rid] = {"name": names[rid], "from": str(eq.index[0].date()), "turnover": run.turnover_per_year, **summary(eq, cash)}
        if rid == "SPY":
            continue
        variants = {"delay2": {"delay": 2}, "cost4x": {"cost": 0.002}}
        rob = {k: summary(engine.run(close, w, start=START, **v).equity[first:], cash) for k, v in variants.items()}
        for k in (6, 11, 16) if rid in monthly else ():
            rob[f"day{k}"] = summary(engine.run(close, weights(rid, k=k), start=START).equity[first:], cash)
        for s in () if rid in fixed else (0.75, 1.25):
            rob[f"lookback{s}"] = summary(engine.run(close, weights(rid, scale=s), start=START).equity[first:], cash)
        res[rid]["robust"] = {k: {p: v[p]["sharpe"] for p in (*SPLITS, "FULL")} | {"worst_excess": min(v[p]["excess"] for p in SPLITS)} for k, v in rob.items()}
        trial_sr += [res[rid]["FULL"]["sharpe"]] + [v["FULL"]["sharpe"] for v in rob.values()]
    n_trials = len(trial_sr)
    ps = []
    for rid in ids:
        r = base[rid].pct_change().dropna()[SPLITS["TRAIN"][0]:]
        ex = r - cash.reindex(r.index)
        var = max(float(np.var(np.array(trial_sr) / 252**0.5, ddof=1)), null_sharpe_variance(len(ex)))  # the stricter of the two
        res[rid]["dsr"] = deflated_sharpe(ex.to_numpy(), n_trials, var_trials=var).dsr
        b = base["E01"].pct_change().reindex(r.index) - cash.reindex(r.index)
        a, c = ex.to_numpy(), b.to_numpy()
        ix = stationary_bootstrap_indices(len(a), 21.0, 2000, np.random.default_rng(7))
        sh = lambda m: m.mean(axis=-1) / m.std(axis=-1) * 252**0.5
        diff = float(sh(a) - sh(c))
        boot = sh(a[ix]) - sh(c[ix])
        p = float((boot - diff >= diff).mean()) if rid != "E01" else 1.0
        res[rid]["vs_6040"] = {"sharpe_gain": diff, "p": p}
        ps.append(p)
    adj = holm(ps)[1]
    for rid, p in zip(ids, adj, strict=True):
        x = res[rid]
        x["vs_6040"]["p_holm"] = float(p)
        beat = all(x[s]["excess"] > 0 for s in SPLITS)
        better = all(x[s]["sharpe"] > res[b][s]["sharpe"] and x[s]["max_dd"] > res[b][s]["max_dd"] for s in SPLITS for b in ("SPY", "E01"))
        x["verdict"] = ("BETTER THAN HOLDING" if better else "PROFITABLE") if beat and x["dsr"] > 0.95 else "PROMISING" if beat else "FAILS"
        x["skill_proven"] = bool(better and p < 0.05)
        x["worst_split_sharpe"] = min(x[s]["sharpe"] for s in SPLITS)
    OUT.write_text(json.dumps({"trials": n_trials, "start": START, "splits": SPLITS, "rules": res,
                               "curves": {k: {str(d.date()): round(float(v), 4) for d, v in e.resample("ME").last().items()} for k, e in base.items()}}, indent=1))
    print("trials", n_trials)
    for rid in [*ids, "SPY"]:
        x = res[rid]
        print(f"{rid:4}{x['name'][:26]:27}{x['FULL']['cagr']:7.1%}{x['FULL']['max_dd']:7.0%}  SR " + " ".join(f"{x[s]['sharpe']:5.2f}" for s in (*SPLITS, 'FULL')) +
              f" w3y{x['worst_3y']:6.0%} to{x['turnover']:5.1f}  dsr {x.get('dsr', 0):.3f} p {x.get('vs_6040', {}).get('p', 1):.3f}/{x.get('vs_6040', {}).get('p_holm', 1):.2f} {x.get('verdict', '')}")


if __name__ == "__main__":
    main()

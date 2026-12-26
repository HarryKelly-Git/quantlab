"""Run the Larry Williams study (docs/WILLIAMS-PREREG.md) and record it in research/alpha.

Usage (from repo root):
  python research/williams/run_williams.py <SPY daily csv: date,open,high,low,close (dividend-adjusted)> [--record]

The price file is not committed (FMP licence). Get it with FMP historical-price-eod-dividend-adjusted for SPY,
1993-01-29 onwards. Data from 2025-01-01 is dropped here: QuantLab's equity holdout is sealed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from quantlab.research.williams import RULES, Costs, run_rule, summarize

OUT = Path(__file__).resolve().parent / "results.json"
SPLITS = {"TRAIN": ("1993-01-01", "2009-12-31"), "OOS": ("2010-01-01", "2024-12-31")}
HOLDOUT_START = "2025-01-01"


def main(argv: list[str]) -> None:
    src = Path(argv[0])
    bars = pd.read_csv(src, parse_dates=["date"]).set_index("date").sort_index()
    bars = bars.loc[: pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)]
    data = {"file": src.name, "rows": len(bars), "first": str(bars.index[0].date()), "last": str(bars.index[-1].date()),
            "sha256_16": hashlib.sha256(bars[["open", "high", "low", "close"]].round(4).to_csv().encode()).hexdigest()[:16]}
    bh = bars["close"].pct_change().fillna(0)
    res = {"data": data, "costs": Costs().__dict__, "splits": SPLITS, "buy_and_hold": {}, "rules": {}}
    for sp, (a, b) in SPLITS.items():
        res["buy_and_hold"][sp] = summarize(bh, None, a, b)
    variants = {"base": (Costs(), False), "stress_2x_costs": (Costs().scaled(2), False),
                "gross_no_costs": (Costs().scaled(0), False), "base_optimistic_fills": (Costs(), True)}
    for rule in RULES:
        res["rules"][rule] = {}
        for v, (costs, opt) in variants.items():
            trades, daily = run_rule(bars, rule, costs, optimistic=opt)
            res["rules"][rule][v] = {sp: summarize(daily, trades, a, b) for sp, (a, b) in SPLITS.items()}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({r: {sp: {k: round(x, 4) for k, x in res["rules"][r]["base"][sp].items() if isinstance(x, float)}
                          for sp in SPLITS} for r in RULES}, indent=1))
    if "--record" in argv:
        from quantlab.alpha.registry import append_run, ledger, spec_hash
        done = {(r["spec_hash"], r["split"], r.get("data_hash")) for r in ledger() if r["hypothesis_id"] == "LW_williams"}
        for k, rule in enumerate(RULES):
            spec = {"prereg": "docs/WILLIAMS-PREREG.md", "rule": rule, "costs": Costs().__dict__}
            for sp in SPLITS:
                if (spec_hash(spec), sp, spec_hash(data)) in done:      # already recorded: keep the ledger clean
                    continue
                m = {v: res["rules"][rule][v][sp] for v in variants}
                m["spy_buy_and_hold"] = res["buy_and_hold"][sp]
                # the five rules are variants of one family: each extra one raises the family's trial count
                append_run(hypothesis_id="LW_williams", family="williams_short_term", spec=spec, split=sp, metrics=m,
                           data=data, conclusion="FAILS", new_variant_ok=k > 0)


if __name__ == "__main__":
    main(sys.argv[1:])

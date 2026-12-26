"""The one pre-registered look at 2025-01-01..2026-12-24. Part A's best verdict was a three-way tie (PROMISING), so C1 is used.

The budget in research/crypto/HOLDOUT_LOCK.json is spent BEFORE any sealed file is opened; a second run refuses.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from quantlab.crypto import data, signals, study

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "crypto"
SPEC = "docs/CRYPTO-TREND-PREREG.md"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-24")


def git(*a: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()


def main() -> None:
    lock = json.loads((OUT / "HOLDOUT_LOCK.json").read_text())
    if lock["evaluations_used"] >= lock["max_evaluations"]:
        raise data.HoldoutError("the holdout evaluation budget is spent")
    if "HOLDOUT EVALUATION" not in git("show", f"HEAD:{SPEC}") or git("status", "--porcelain"):
        raise data.HoldoutError("commit the pre-registration and the development results first")
    dev = json.loads((OUT / "dev_results.json").read_text())
    if dev["part_a"]["C1"]["verdict"] != max((a["verdict"] for a in dev["part_a"].values()),
                                             key=["FAILS", "PROMISING", "PROFITABLE", "BETTER THAN HOLDING"].index):
        raise data.HoldoutError("C1 is not the best development rule")
    lock["evaluations_used"] += 1
    lock["evaluations"].append({"rule": "C1", "commit": git("rev-parse", "HEAD"), "ts": pd.Timestamp.now(tz="UTC").isoformat()})
    (OUT / "HOLDOUT_LOCK.json").write_text(json.dumps(lock, indent=1))

    o, c = study.pair(*(data.read(data.folder() / f"SEALED_{s}_1D_full.csv")[:END] for s in ("BTCUSD", "ETHUSD")))
    n0 = c.index.get_loc(START) - 1                       # flat at the last close of 2024; first fill at the first open of 2025
    res, curves = {"window": [str(START.date()), str(END.date())], "last_bar": str(c.index[-1].date())}, {}
    for k, w in {"C1": signals.c1_donchian_ensemble(c), "HOLD": signals.hold(c)}.items():
        e, run = study.run_portfolio(o, c, w, warmup=n0)
        e = study.daily(e)
        res[k] = {**study.stats(e), "trades": int(run.trades[0]), "avg_invested": float(run.weights.sum(axis=1).mean()),
                  "by_year": {y: float(e[:f"{y}-12-31"].iloc[-1] / e[:f"{int(y) - 1}-12-31"].iloc[-1] - 1) for y in ("2025", "2026")}}
        curves[k] = [[str(d.date()), round(float(v), 4)] for d, v in e.items()]
    a, b = res["C1"], res["HOLD"]
    safer = a["sharpe"] > b["sharpe"] and a["max_drawdown"] > b["max_drawdown"]
    res["verdict"] = ("CONFIRMED" if a["total_return"] > 0 else "PARTLY CONFIRMED") if safer else "NOT CONFIRMED"
    (OUT / "holdout_result.json").write_text(json.dumps(res, indent=1))
    (OUT / "holdout_curves.json").write_text(json.dumps(curves))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

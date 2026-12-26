"""Copy the GitHub sweep and ETF allocation results into the append-only research ledger. Refuses to add them twice."""
from __future__ import annotations

import json
from pathlib import Path

from quantlab.alpha.registry import append_run, ledger

R = Path(__file__).resolve().parents[3] / "research"
SPEC = {"prereg": "docs/GITHUB-STRATEGIES-PREREG.md"}


def main() -> None:
    if any(r["family"] in ("github_sweep", "etf_allocation") for r in ledger()):
        raise SystemExit("already recorded")
    g, final = (json.loads((R / "github" / f).read_text(encoding="utf-8")) for f in ("summary.json", "final_check.json"))
    append_run(hypothesis_id="GITHUB_BOTS", family="github_sweep", spec={**SPEC, "configurations": g["strategies"]}, split="ALL_2018_2024",
               metrics={k: g[k] for k in ("ran", "traded", "look_ahead", "clean", "profitable", "beat_hold", "median_total", "spa_vs_hold", "max_dsr")},
               conclusion="CONSISTENT WITH LUCK")
    append_run(hypothesis_id="GITHUB_FINALISTS", family="github_sweep", spec={**SPEC, "rules": 2}, split="CHECK_2025_2026",
               metrics=final["results"], conclusion=final["verdict"])
    a = json.loads((R / "allocation" / "results.json").read_text(encoding="utf-8"))
    for k, r in a["rules"].items():
        if k != "SPY":
            append_run(hypothesis_id=f"ETF_{k}", family="etf_allocation", spec={**SPEC, "rule": k, "trials": a["trials"]}, split="ALL_2008_2024",
                       metrics={m: r[m] for m in ("TRAIN", "VAL", "OOS", "FULL", "dsr", "vs_6040")}, conclusion=r["verdict"])


if __name__ == "__main__":
    main()

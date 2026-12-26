"""Copy the crypto study's saved results into the append-only research ledger. Refuses to add them twice."""
from __future__ import annotations

import json
from pathlib import Path

from quantlab.alpha.registry import append_run, ledger

D = Path(__file__).resolve().parents[3] / "research" / "crypto"
FAMILY = "crypto_trend"


def main() -> None:
    if any(r["family"] == FAMILY for r in ledger()):
        raise SystemExit("already recorded")
    dev, hold = json.loads((D / "dev_results.json").read_text()), json.loads((D / "holdout_result.json").read_text())
    spec = {"prereg": "docs/CRYPTO-TREND-PREREG.md", "code": dev["commit"]}
    for k, r in dev["part_a"].items():
        append_run(hypothesis_id=f"CRYPTO_{k}", family=FAMILY, spec={**spec, "rule": k}, split="ALL_2016_2024",
                   metrics={k2: r[k2] for k2 in ("splits", "timing", "deflated_sharpe_prob", "checks")}, conclusion=r["verdict"])
    b = dev["part_b"]
    append_run(hypothesis_id="CRYPTO_YOUTUBE", family=FAMILY, spec={**spec, "rules": 14, "configurations": len(b)}, split="ALL_2016_2024",
               metrics={"profitable_all_periods": sum(r["profitable"] for r in b), "spa": dev["part_b_family"]["spa"]},
               conclusion="CONSISTENT WITH LUCK")
    append_run(hypothesis_id="CRYPTO_C1", family=FAMILY, spec={**spec, "rule": "C1"}, split="HOLDOUT_2025_2026",
               metrics={"C1": hold["C1"], "HOLD": hold["HOLD"]}, conclusion=hold["verdict"])


if __name__ == "__main__":
    main()

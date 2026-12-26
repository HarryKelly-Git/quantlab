"""Crypto page data: the saved study (research/crypto) and the paper bot's own journal. Read-only, no order path."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

from quantlab.config import Config
from quantlab.crypto.youtube import RULES as VIDEO_RULES

ROOT = Path(__file__).resolve().parents[3] / "research" / "crypto"
PERIODS = {"TRAIN": "Aug 2016 to 2019", "VAL": "2020 to 2021", "OOS": "2022 to 2024"}
RULE_NAMES = {"C1": "Trend blend (the bot's rule)", "C2": "Above its 200-day average", "C3": "Up over 28 days"}
BAR_NAMES = {"4H": "4 hours", "1D": "1 day", "1W": "1 week"}
MARKET_NAMES = {"BTCUSD": "Bitcoin", "ETHUSD": "Ether", "SPY": "S&P 500 fund", "GCUSD": "Gold", "EURUSD": "Euro"}
STRESS_NAMES = {"one day late": "Every trade one day late", "double costs": "Double the trading costs",
                "vol target 15%": "Smaller positions (15% risk target)", "vol target 40%": "Bigger positions (40% risk target)",
                "4H bars": "4-hour bars", "1W bars": "Weekly bars", "best 1% of days removed": "Best 1% of days removed",
                "best 5% of days removed": "Best 5% of days removed"}


def _load(name: str, area: str = "crypto") -> Any:
    p = ROOT.parent / area / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _beats_hold(r: dict[str, Any]) -> bool:
    """Made money AND had a better Sharpe than holding in every period. A wiped-out period has no Sharpe."""
    return r["profitable"] and all(r["splits"][s].get("sharpe", -9.0) > r["hold"][s].get("sharpe", 9.0) for s in PERIODS)


def _tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    full = [r["splits"]["FULL"]["cagr"] for r in rows]
    return {"setups": len(rows), "profitable": sum(r["profitable"] for r in rows),
            "beat_hold": sum(_beats_hold(r) for r in rows), "median_cagr": median(full), "best_cagr": max(full)}


def bot_panel(config: Config) -> dict[str, Any]:
    d = config.path("crypto_bot.state_dir")
    state = json.loads((d / "state.json").read_text(encoding="utf-8")) if (d / "state.json").exists() else {}
    lines = (d / "journal.jsonl").read_text(encoding="utf-8").splitlines() if (d / "journal.jsonl").exists() else []
    runs = [json.loads(x) for x in lines if x.strip()]
    signal = next((r for r in reversed(runs) if r.get("target_weights")), None)
    return {"state": state, "runs": runs[::-1][:15], "n_runs": len(runs), "last": runs[-1] if runs else None, "signal": signal,
            "equity": [[r["at"][:10], r["equity"]] for r in runs if r.get("equity")]}


def github_panel() -> dict[str, Any] | None:
    """The sweep of ready-made GitHub bot strategies, as steps that each remove some."""
    g = _load("summary.json", "github")
    if not g:
        return None
    steps = [("Different strategies found", g["strategies"]), ("Ran on the price data", g["ran"]),
             ("Traded at least 30 times in seven years", g["traded"]), ("Not caught using future prices", g["clean"]),
             ("Made money in all three periods", g["profitable"]), ("Also beat holding Bitcoin in all three", g["beat_hold"]),
             ("Unlikely to be luck", g["n_dsr95"] if g["spa_vs_hold"] < 0.05 else 0)]
    return {**g, "steps": [{"name": n, "count": c, "share": 100 * c / steps[0][1]} for n, c in steps],
            "final": _load("final_check.json", "github")}


def funds_panel() -> dict[str, Any] | None:
    a = _load("results.json", "allocation")
    if not a:
        return None
    rows = [{"key": k, **{f: r[f] for f in ("name", "TRAIN", "VAL", "OOS", "FULL", "worst_3y")}, "verdict": r.get("verdict", "")}
            for k, r in a["rules"].items() if k != "SPY"]
    rows.sort(key=lambda r: -r["FULL"]["sharpe"])
    return {"rows": rows, "spy": a["rules"]["SPY"], "trials": a["trials"], "positive": sum(r["verdict"] != "FAILS" for r in rows),
            "better": sum(r["verdict"] == "BETTER THAN HOLDING" for r in rows), "passed": sum(r["verdict"] in ("PROFITABLE", "BETTER THAN HOLDING") for r in rows)}


def crypto_state(config: Config) -> dict[str, Any] | None:
    dev, hold = _load("dev_results.json"), _load("holdout_result.json")
    if not dev or not hold:
        return None
    a, b, bench = dev["part_a"], dev["part_b"], dev["benchmark"]
    curves, hcurves = _load("dev_curves.json"), _load("holdout_curves.json")
    video = []
    for key, (_, title, vid, views, _reading) in VIDEO_RULES.items():
        rows = [r for r in b if r["rule"] == key]
        video.append({"title": title, "url": f"https://www.youtube.com/watch?v={vid}", "views": views, **_tally(rows)})
    video.sort(key=lambda r: (-r["profitable"], -r["median_cagr"]))
    bars = [{"name": BAR_NAMES[k], **_tally([r for r in b if r["bar"] == k])} for k in BAR_NAMES]
    markets = [{"name": MARKET_NAMES[k], **_tally([r for r in b if r["market"] == k])} for k in MARKET_NAMES]
    stress = [{"name": STRESS_NAMES.get(k, k[:1].upper() + k[1:] if k.startswith("only") else f"Same rule on {k[:-3]}"),
               "cagr": v["FULL"]["cagr"], "sharpe": v["FULL"]["sharpe"], "max_drawdown": v["FULL"]["max_drawdown"]}
              for k, v in dev["robustness"].items() if "FULL" in v]
    return {
        "bot": bot_panel(config), "github": github_panel(), "funds": funds_panel(), "window": dev["window"], "configurations": dev["configurations"],
        "rules": [{"key": k, "name": RULE_NAMES[k], **a[k]} for k in RULE_NAMES], "benchmark": bench, "periods": PERIODS,
        "holdout": hold, "video": video, "bars": bars, "markets": markets, "stress": stress,
        "video_setups": len(b), "video_profitable": sum(r["profitable"] for r in b),
        "video_beat_hold": sum(_beats_hold(r) for r in b), "spa_p": dev["part_b_family"]["spa"]["p_value"],
        "charts": {
            "dev": {"log": True, "series": [{"name": "Trend blend", "slot": 1, "points": curves["C1"]},
                                            {"name": "200-day average", "slot": 2, "points": curves["C2"]},
                                            {"name": "28-day momentum", "slot": 3, "points": curves["C3"]},
                                            {"name": "Holding both", "slot": 0, "points": curves["HOLD"]}]},
            "holdout": {"log": False, "series": [{"name": "Trend blend", "slot": 1, "points": hcurves["C1"]},
                                                 {"name": "Holding both", "slot": 0, "points": hcurves["HOLD"]}]}},
    }

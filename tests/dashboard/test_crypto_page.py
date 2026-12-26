"""The crypto page renders the saved study, and the paper bot's journal when there is one."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from quantlab.dashboard.app import create_app
from quantlab.dashboard.crypto import crypto_state


def test_page_without_and_with_bot_runs(ctx):
    c = TestClient(create_app(ctx))
    page = c.get("/crypto")
    assert page.status_code == 200 and "has not run on this computer yet" in page.text
    d = ctx.config.path("crypto_bot.state_dir")
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps({"paused": True, "paused_reason": "<b>x</b>"}))
    (d / "journal.jsonl").write_text(json.dumps({
        "at": "2026-12-26T00:10:00+00:00", "status": "TRADED", "reason": "1 order(s)", "bar_day": "2026-12-25",
        "closes": {"BTC/USD": 100.0, "ETH/USD": 10.0}, "target_weights": {"BTC/USD": 0.25, "ETH/USD": 0.0}, "equity": 100000.0,
        "orders": [{"side": "buy", "symbol": "BTC/USD", "status": "FILLED"}]}) + "\n")
    text = c.get("/crypto").text
    assert "25.0%" in text and "75.0%" in text and "$100,000.00" in text
    assert "<b>x</b>" not in text and "&lt;b&gt;x&lt;/b&gt;" in text


def test_numbers_match_the_saved_results(ctx):
    s = crypto_state(ctx.config)
    assert s["video_setups"] == sum(r["setups"] for r in s["video"]) == sum(r["setups"] for r in s["bars"]) == 336
    assert s["video_profitable"] == sum(r["profitable"] for r in s["markets"]) == 62
    assert s["video_beat_hold"] == 3


def test_wider_search_numbers_match_the_saved_results(ctx):
    s = crypto_state(ctx.config)
    g, f = s["github"], s["funds"]
    counts = [r["count"] for r in g["steps"]]
    assert counts == sorted(counts, reverse=True) and counts[0] == 1437
    assert g["ran"] + g["timed_out"] + g["could_not_run"] == g["strategies"]
    assert g["traded"] - g["look_ahead"] == g["clean"]
    assert len(f["rows"]) == 24 and f["passed"] == 0
    text = TestClient(create_app(ctx)).get("/crypto").text
    assert "What ready-made GitHub bots did" in text and "S&amp;P 500, just holding" in text

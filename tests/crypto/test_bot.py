"""The crypto PAPER bot against a fake Alpaca (SYNTHETIC prices, no network)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from quantlab.config import PAPER_TRADING_BASE_URL
from quantlab.crypto.bot import COINS, CryptoBot
from quantlab.core.types import Side
from quantlab.crypto.signals import c1_donchian_ensemble
from quantlab.execution.broker import OrderRequest

NOW = datetime(2026, 3, 2, 0, 10, tzinfo=timezone.utc)


def closes(drift=0.004, days=700, end="2026-03-01"):
    rng = np.random.default_rng(3)
    idx = pd.date_range(end=end, periods=days, freq="D", tz="UTC")
    r = rng.normal(drift, 0.02, (days, 2))
    return pd.DataFrame(1000 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list(COINS))


class Data:
    def __init__(self, df, age=5):
        self.df, self.age = df, age

    def daily_closes(self, start):
        return self.df.copy()

    def quotes(self):
        t = (pd.Timestamp(NOW) - pd.Timedelta(seconds=self.age)).isoformat()
        px = self.df[self.df.index < "2026-03-02"].iloc[-1]
        return {c: {"bid": px[c] * 0.9995, "ask": px[c] * 1.0005, "t": t} for c in COINS}


class Resp:
    def __init__(self, body, status=200):
        self.status_code, self.headers = status, {"content-type": "application/json"}
        self.content = json.dumps(body).encode()


class FakeAlpaca:
    """Fills market orders at once and takes the fee in the asset received, as Alpaca documents."""

    def __init__(self, data, cash=100_000.0, pos=None, fill=True):
        self.data, self.cash, self.pos, self.fill, self.orders = data, cash, dict(pos or {}), fill, {}

    def px(self, flat):
        return next(q for s, q in self.data.quotes().items() if s.replace("/", "") == flat)

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        assert url.startswith(PAPER_TRADING_BASE_URL + "/")
        path = url[len(PAPER_TRADING_BASE_URL):]
        if path == "/v2/account":
            eq = self.cash + sum(q * (self.px(s)["bid"] if s in ("BTCUSD", "ETHUSD") else 1) for s, q in self.pos.items())
            return Resp({"cash": str(self.cash), "equity": str(eq), "status": "ACTIVE"})
        if path == "/v2/positions":
            return Resp([{"symbol": s, "qty": str(q), "qty_available": str(q), "side": "long"} for s, q in self.pos.items()])
        if path == "/v2/orders:by_client_order_id":
            return Resp(self.orders[params["client_order_id"]])
        if path == "/v2/orders" and method == "GET":
            return Resp([o for o in self.orders.values() if o["status"] == "new"])
        assert (method, path) == ("POST", "/v2/orders")
        assert json["client_order_id"] not in self.orders, "the same order was sent twice"
        o = {**json, "id": str(len(self.orders)), "status": "filled" if self.fill else "new"}
        if self.fill:
            s, q, quote = json["symbol"].replace("/", ""), float(json["qty"]), self.px(json["symbol"].replace("/", ""))
            if json["side"] == "buy":
                self.cash -= q * quote["ask"]
                assert self.cash >= 0
                self.pos[s] = self.pos.get(s, 0) + q * 0.9975
            else:
                left = self.pos[s] - q
                assert left > -1e-9
                self.cash += q * quote["bid"] * 0.9975
                self.pos.pop(s) if left < 1e-9 else self.pos.update({s: left})
            o |= {"filled_qty": json["qty"], "filled_avg_price": str(quote["bid"])}
        self.orders[json["client_order_id"]] = o
        return Resp(o)


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("ALPACA_CRYPTO_PAPER_KEY_ID", "crypto-key")
    monkeypatch.setenv("ALPACA_CRYPTO_PAPER_SECRET_KEY", "crypto-secret")
    monkeypatch.delenv("ALPACA_PAPER_KEY_ID", raising=False)


def make(config, tmp_path, data, **kw):
    cfg = config.with_overrides({"crypto_bot": {"state_dir": str(tmp_path / "cb")}})
    alp = FakeAlpaca(data, **kw)
    return CryptoBot(cfg, data=data, session=alp, now=lambda: NOW, sleep=lambda s: None), alp


def test_signal_only_without_keys(config, tmp_path, monkeypatch):
    for k in ("ALPACA_CRYPTO_PAPER_KEY_ID", "ALPACA_CRYPTO_PAPER_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    df = closes()
    bot, alp = make(config, tmp_path, Data(df))
    r = bot.run()
    assert r["status"] == "SIGNAL_ONLY" and not alp.orders
    want = c1_donchian_ensemble(df).iloc[-1] * 0.5
    assert r["target_weights"] == pytest.approx(want.to_dict())


def test_buys_to_target_then_runs_once_a_day(config, tmp_path, keys):
    bot, alp = make(config, tmp_path, Data(closes()))
    r = bot.run()
    assert r["status"] == "TRADED" and {o["side"] for o in r["orders"]} == {"buy"}
    for c in COINS:
        got = alp.pos[c.replace("/", "")] * alp.px(c.replace("/", ""))["bid"] / 100_000
        assert got == pytest.approx(r["target_weights"][c], abs=0.005)
    n = len(alp.orders)
    assert bot.run()["reason"] == "today's run already finished" and len(alp.orders) == n
    assert len(bot.journal()) == 2


def test_downtrend_sells_everything(config, tmp_path, keys):
    d = Data(closes(drift=-0.01))
    bot, alp = make(config, tmp_path, d, cash=50_000.0, pos={"BTCUSD": 10_000 / closes(-0.01).iloc[-1, 0]})
    r = bot.run()
    assert r["target_weights"] == {c: 0.0 for c in COINS}
    assert r["status"] == "TRADED" and alp.pos == {}


def test_unfinished_day_is_ignored(config, tmp_path, keys):
    df = closes()
    spike = pd.concat([df, pd.DataFrame([[1.0, 1.0]], index=pd.DatetimeIndex(["2026-03-02"], tz="UTC"), columns=df.columns)])
    a, _ = make(config, tmp_path / "a", Data(df))
    b, _ = make(config, tmp_path / "b", Data(spike))
    assert a.run()["target_weights"] == b.run()["target_weights"]


@pytest.mark.parametrize("data, why", [
    (Data(closes(end="2026-02-27")), "no finished bar"),
    (Data(closes().drop(closes().index[-60:-50])), "daily bars are missing"),
    (Data(closes(days=200)), "daily bars are missing"),
    (Data(closes(), age=3600), "seconds old"),
])
def test_bad_data_means_no_trade(config, tmp_path, keys, data, why):
    bot, alp = make(config, tmp_path, data)
    r = bot.run()
    assert r["status"] == "NO_TRADE" and why in r["reason"] and not alp.orders


def test_refuses_the_stock_bots_account(config, tmp_path, keys, monkeypatch):
    bot, alp = make(config, tmp_path, Data(closes()), pos={"AAPL": 5})
    assert "holds AAPL" in bot.run()["reason"] and not alp.orders
    monkeypatch.setenv("ALPACA_PAPER_KEY_ID", "crypto-key")
    bot, alp = make(config, tmp_path, Data(closes()))
    assert "stock bot's keys" in bot.run()["reason"] and not alp.orders


def test_drawdown_stop_sells_and_waits_for_a_person(config, tmp_path, keys):
    d = Data(closes())
    bot, alp = make(config, tmp_path, d, cash=60_000.0, pos={"BTCUSD": 10_000 / closes().iloc[-1, 0]})
    bot._save_state(peak_equity=100_000.0)
    assert bot.run()["status"] == "DRAWDOWN_STOP" and alp.pos == {}
    n = len(alp.orders)
    assert bot.run()["status"] == "DRAWDOWN_STOP" and len(alp.orders) == n
    bot.set_paused(False, "reviewed")
    assert bot.run()["status"] == "TRADED"


def test_pause_blocks_trading(config, tmp_path, keys):
    bot, alp = make(config, tmp_path, Data(closes()))
    bot.set_paused(True, "holiday")
    assert bot.run()["reason"] == "paused: holiday" and not alp.orders


def test_no_buys_when_a_sell_does_not_fill(config, tmp_path, keys):
    d = Data(closes())
    bot, alp = make(config, tmp_path, d, cash=1_000.0, pos={"BTCUSD": 99_000 / closes().iloc[-1, 0]}, fill=False)
    r = bot.run()
    assert r["status"] == "INCOMPLETE" and [o["side"] for o in r["orders"]] == ["sell"]
    assert bot.run()["reason"] == "an order is still open"


def test_ioc_is_only_for_crypto_pairs():
    ok = dict(client_order_id="a", side=Side.BUY, qty=1.0)
    OrderRequest(symbol="BTC/USD", time_in_force="ioc", **ok)
    for symbol, tif in (("AAPL", "ioc"), ("BTC/USD", "day"), ("BTC/USD", "opg")):
        with pytest.raises(ValueError):
            OrderRequest(symbol=symbol, time_in_force=tif, **ok)

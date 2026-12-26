"""Crypto trend PAPER bot: rule C1 on BTC and ETH, once a day after 00:00 UTC.

It trades only through ``AlpacaPaperBroker`` (paper endpoint only) and only on its own paper account. Anything
missing, stale or unexpected ends the run as NO_TRADE with the reason. Without keys it reports the signal only.
Files under ``crypto_bot.state_dir``: ``state.json`` (peak equity, pause, last finished day) and ``journal.jsonl``
(one line per run, append-only).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from quantlab.config import Config
from quantlab.core.types import OrderStatus, Side
from quantlab.crypto.engine import needs_trade
from quantlab.crypto.signals import c1_donchian_ensemble
from quantlab.execution.alpaca_paper import AlpacaPaperBroker
from quantlab.execution.broker import BrokerError, BrokerOrder, OrderRequest
from quantlab.logging_setup import get_logger, log_event
from quantlab.secrets import get_secret

log = get_logger("crypto.bot")

COINS = ("BTC/USD", "ETH/USD")
SHARE_PER_COIN = 1.0 / len(COINS)
_FINAL = {OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED}


class NoTrade(Exception):
    """The run must not trade; the message is the reason."""


def _flat(symbol: str) -> str:
    """Alpaca takes orders as BTC/USD and reports positions as BTCUSD."""
    return symbol.replace("/", "")


class AlpacaCryptoData:
    """Public crypto market data (no key needed)."""

    def __init__(self, base_url: str, session: Any = None, timeout: float = 30.0):
        self.base_url, self.session, self.timeout = base_url.rstrip("/"), session or requests.Session(), timeout

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            r = self.session.get(f"{self.base_url}/v1beta3/crypto/us/{path}", params=params, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            raise NoTrade(f"market data unavailable ({path}): {type(exc).__name__}") from None

    def daily_closes(self, start: str) -> pd.DataFrame:
        rows: dict[str, dict[str, float]] = {c: {} for c in COINS}
        params: dict[str, Any] = {"symbols": ",".join(COINS), "timeframe": "1Day", "start": start, "limit": 10000}
        while True:
            page = self._get("bars", params)
            for sym, bars in (page.get("bars") or {}).items():
                for b in bars:
                    rows[sym][b["t"]] = float(b["c"])
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
        df = pd.DataFrame({c: pd.Series(rows[c], dtype="float64") for c in COINS})
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    def quotes(self) -> dict[str, dict[str, Any]]:
        raw = self._get("latest/quotes", {"symbols": ",".join(COINS)}).get("quotes") or {}
        return {s: {"bid": float(q["bp"]), "ask": float(q["ap"]), "t": q["t"]} for s, q in raw.items()}


class CryptoBot:
    def __init__(self, config: Config, *, data: Any = None, session: Any = None, now: Any = None, sleep: Any = time.sleep):
        self.cfg = config.section("crypto_bot")
        self.dir = config.path("crypto_bot.state_dir")
        self.data = data or AlpacaCryptoData(config.get("providers.alpaca.data_base_url"))
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self.key_env, self.secret_env = self.cfg["key_id_env"], self.cfg["secret_env"]
        self._stock_key_env = config.get("providers.alpaca.key_id_env", "ALPACA_PAPER_KEY_ID")
        self.broker = AlpacaPaperBroker(config.with_overrides(
            {"providers": {"alpaca": {"key_id_env": self.key_env, "secret_env": self.secret_env}}}),
            session=session, sleep=sleep)

    # -- files ------------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        p = self.dir / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _save_state(self, **changes: Any) -> dict[str, Any]:
        s = {**self.state(), **changes}
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(s, indent=2), encoding="utf-8")
        os.replace(tmp, self.dir / "state.json")
        return s

    def _journal(self, row: dict[str, Any]) -> dict[str, Any]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        log_event(log, f"crypto bot {row['status']}: {row.get('reason', '')}")
        return row

    def journal(self) -> list[dict[str, Any]]:
        p = self.dir / "journal.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []

    def status(self) -> dict[str, Any]:
        runs = self.journal()
        return {"mode": "PAPER" if self.broker.is_configured else "SIGNAL_ONLY", "state": self.state(),
                "runs": len(runs), "last_run": runs[-1] if runs else None}

    def set_paused(self, paused: bool, reason: str) -> dict[str, Any]:
        changes: dict[str, Any] = {"paused": paused, "paused_reason": reason if paused else None}
        if not paused:
            changes |= {"drawdown_stop": False, "peak_equity": None}     # measure the next fall from here
        self._save_state(**changes)
        return self._journal({"at": self._now().isoformat(), "status": "PAUSED" if paused else "RESUMED", "reason": reason})

    # -- signal -----------------------------------------------------------------------------------
    def targets(self, today: pd.Timestamp) -> tuple[dict[str, float], dict[str, float], str]:
        """Target share of equity per coin, the closes behind it, and the day of those closes."""
        close = self.data.daily_closes(self.cfg["history_start"])
        close = close[close.index.normalize() < today]                    # finished UTC days only
        yesterday = today - timedelta(days=1)
        if close.empty or close.index[-1].normalize() != yesterday or close.iloc[-1].isna().any():
            raise NoTrade(f"no finished bar for {yesterday.date()} on every coin")
        need = int(self.cfg["min_history_days"])
        window = pd.date_range(yesterday - timedelta(days=need - 1), yesterday, freq="D")
        missing = int(close.reindex(window).isna().any(axis=1).sum())
        if missing > int(self.cfg["max_missing_days"]):
            raise NoTrade(f"{missing} of the last {need} daily bars are missing")
        w = c1_donchian_ensemble(close.dropna()).iloc[-1] * SHARE_PER_COIN
        return ({c: float(w[c]) for c in COINS}, {c: float(close[c].iloc[-1]) for c in COINS}, str(yesterday.date()))

    def _quotes(self, closes: dict[str, float], now: datetime) -> dict[str, dict[str, Any]]:
        q = self.data.quotes()
        for c in COINS:
            if c not in q:
                raise NoTrade(f"no quote for {c}")
            bid, ask = q[c]["bid"], q[c]["ask"]
            age = (pd.Timestamp(now) - pd.Timestamp(q[c]["t"])).total_seconds()
            if not 0 < bid <= ask or (ask - bid) / bid > float(self.cfg["max_spread"]):
                raise NoTrade(f"{c} quote is unusable (bid {bid}, ask {ask})")
            if age > float(self.cfg["max_quote_age_seconds"]):
                raise NoTrade(f"{c} quote is {age:.0f} seconds old")
            if abs(bid / closes[c] - 1.0) > 0.30:
                raise NoTrade(f"{c} quote is more than 30% away from the last close")
        return q

    # -- orders -----------------------------------------------------------------------------------
    def _send(self, symbol: str, side: Side, qty: float, day: str, tag: str) -> BrokerOrder:
        """One order per coin, side and day: the fixed id means a re-run can never double it."""
        cid = f"cx-{day}-{_flat(symbol)}-{tag}"
        o = self.broker.submit_order(OrderRequest(client_order_id=cid, symbol=symbol, side=side, qty=qty,
                                                  time_in_force="ioc", decision_session=day))
        waited = 0.0
        while o.status not in _FINAL and waited < float(self.cfg["fill_wait_seconds"]):
            self._sleep(2.0)
            waited += 2.0
            o = self.broker.get_order_by_client_id(cid) or o
        return o

    def _sell_qty(self, position: Any, usd: float | None, bid: float) -> float:
        free = float(position.raw.get("qty_available") or position.qty)
        return free if usd is None else min(free, usd / bid)

    # -- the daily run ------------------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        now = self._now()
        row: dict[str, Any] = {"at": now.isoformat(), "rule": "C1", "orders": []}
        try:
            self._run(now, row)
        except NoTrade as exc:
            row |= {"status": "NO_TRADE", "reason": str(exc)}
        except BrokerError as exc:
            row |= {"status": "NO_TRADE" if not row["orders"] else "INCOMPLETE", "reason": f"broker: {exc}"}
        return self._journal(row)

    def _run(self, now: datetime, row: dict[str, Any]) -> None:
        today = pd.Timestamp(now).tz_convert("UTC").normalize()
        day = str(today.date())
        target, closes, bar_day = self.targets(today)
        row |= {"bar_day": bar_day, "closes": closes, "target_weights": target}
        if not self.broker.is_configured:
            row |= {"status": "SIGNAL_ONLY", "reason": f"{self.key_env} and {self.secret_env} are not set"}
            return
        own, stock = get_secret(self.key_env), get_secret(self._stock_key_env)
        if stock and own and own.reveal() == stock.reveal():
            raise NoTrade("these are the stock bot's keys; the crypto bot needs its own paper account")

        acct = self.broker.account()
        if acct.trading_blocked or str(acct.status).upper() != "ACTIVE" or not acct.equity or acct.equity <= 0:
            raise NoTrade(f"paper account is not ready (status {acct.status})")
        pos = {p.symbol.replace("/", ""): p for p in self.broker.positions()}
        foreign = sorted(set(pos) - {_flat(c) for c in COINS})
        if foreign:
            raise NoTrade(f"the account holds {', '.join(foreign)}; the crypto bot needs its own paper account")
        if self.broker.list_orders("open"):
            raise NoTrade("an order is still open")
        quotes = self._quotes(closes, now)
        equity = float(acct.equity)
        current = {c: (pos[_flat(c)].qty * quotes[c]["bid"] / equity if _flat(c) in pos else 0.0) for c in COINS}
        row |= {"equity": equity, "weights_before": current}

        st = self.state()
        peak = max(float(st.get("peak_equity") or 0.0), equity)
        fall = 1.0 - equity / peak
        stop = bool(st.get("drawdown_stop")) or fall >= float(self.cfg["max_drawdown"])
        self._save_state(peak_equity=peak, last_equity=equity)
        row["fall_from_peak"] = fall
        if stop:
            self._save_state(paused=True, drawdown_stop=True, paused_reason=f"equity fell {fall:.1%} from its peak")
            for c in COINS:
                if _flat(c) in pos:
                    self._record(row, self._send(c, Side.SELL, self._sell_qty(pos[_flat(c)], None, 1.0), day, "X"))
            row |= {"status": "DRAWDOWN_STOP", "reason": "sold everything; paused until a person resumes"}
            return
        if st.get("paused"):
            raise NoTrade(f"paused: {st.get('paused_reason')}")
        if st.get("last_day") == day:
            raise NoTrade("today's run already finished")

        trade = {c: bool(needs_trade(target[c], current[c])) for c in COINS}
        small, big = float(self.cfg["min_order_usd"]), float(self.cfg["max_order_usd"])
        for c in COINS:                                                    # sells first: they fund the buys
            usd = (current[c] - target[c]) * equity
            if trade[c] and usd > 0:
                full = target[c] <= 0 and usd <= big
                if full or usd >= small:
                    q = self._sell_qty(pos[_flat(c)], None if full else min(usd, big), quotes[c]["bid"])
                    self._record(row, self._send(c, Side.SELL, q, day, "S"))
        if any(o["status"] != "FILLED" for o in row["orders"]):
            row |= {"status": "INCOMPLETE", "reason": "a sell did not fill, so nothing was bought"}
            return
        cash = float(self.broker.account().cash)
        for c in COINS:
            usd = min((target[c] - current[c]) * equity, big, cash * 0.99)
            if trade[c] and target[c] > current[c] and usd >= small:
                o = self._send(c, Side.BUY, usd / quotes[c]["ask"], day, "B")
                self._record(row, o)
                cash -= usd
        done = all(o["status"] == "FILLED" for o in row["orders"])
        self._save_state(last_day=day)
        row |= {"status": "TRADED" if row["orders"] and done else "INCOMPLETE" if row["orders"] else "NO_CHANGE",
                "reason": f"{len(row['orders'])} order(s)" if row["orders"] else "already close enough to the target"}

    @staticmethod
    def _record(row: dict[str, Any], o: BrokerOrder) -> None:
        row["orders"].append({"id": o.client_order_id, "symbol": o.symbol, "side": o.side.value if o.side else None,
                              "qty": o.qty, "status": o.status.name, "filled_qty": o.filled_qty,
                              "price": o.filled_avg_price, "reason": o.reason})

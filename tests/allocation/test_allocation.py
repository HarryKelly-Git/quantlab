"""ETF allocation rules: no look-ahead, valid weights and hand-checked accounting. Prices are synthetic."""

import numpy as np
import pandas as pd
import pytest

from quantlab.allocation import engine, rules

FUNDS = sorted({*rules.TWELVE, *rules.SECTORS, *rules.CORE, "IEF", "SHY", "AGG", "TIP", "BIL", "SSO", "UPRO", "TQQQ", "TMF"})


@pytest.fixture(scope="module")
def close() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2015-01-01", periods=900)
    r = rng.normal(0.0002, 0.01, (len(idx), len(FUNDS))) + rng.normal(0, 0.006, (len(idx), 1))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=FUNDS)


def _weights(rid, close):
    extra = {"ibs_values": (close * 7.3) % 1.0} if rid == "E23" else {}
    return rules.RULES[rid][1](close, **extra)


@pytest.mark.parametrize("rid", list(rules.RULES))
def test_rule_never_uses_later_prices(rid, close):
    full = _weights(rid, close)
    assert full.notna().any(axis=1).sum() > 5
    for cut in (520, 611, 742, 899):
        pd.testing.assert_frame_equal(_weights(rid, close.iloc[:cut]), full.iloc[:cut], check_freq=False)


@pytest.mark.parametrize("rid", list(rules.RULES))
def test_weights_are_long_only_and_unlevered(rid, close):
    w = _weights(rid, close).dropna(how="all")
    assert (w >= -1e-12).all().all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()


def _two(spy):
    idx = pd.bdate_range("2020-01-01", periods=len(spy))
    return pd.DataFrame({"BIL": 100.0, "SPY": spy}, index=idx)


def test_trade_happens_at_the_next_close():
    c = _two([100.0, 110.0, 121.0, 133.1])
    w = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    w.iloc[0] = [0.0, 1.0]
    eq = engine.run(c, w, cost=0.0).equity
    assert eq.tolist() == pytest.approx([1.0, 1.0, 1.1, 1.21])


def test_cost_is_charged_on_every_dollar_traded():
    c = _two([100.0, 100.0, 100.0])
    w = pd.DataFrame([[0.0, 1.0], [np.nan, np.nan], [np.nan, np.nan]], index=c.index, columns=c.columns)
    assert engine.run(c, w, cost=0.001).equity.iloc[-1] == pytest.approx(1 - 0.002)


def test_same_close_trading_is_refused():
    c = _two([100.0, 100.0])
    with pytest.raises(ValueError):
        engine.run(c, c * np.nan, delay=0)


def test_leverage_is_refused():
    c = _two([100.0, 100.0])
    with pytest.raises(ValueError):
        engine.run(c, c * 0 + 0.7)

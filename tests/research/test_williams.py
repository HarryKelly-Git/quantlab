"""Synthetic checks of the Williams rule simulator (no market data)."""
import numpy as np
import pandas as pd
import pytest

from quantlab.research.williams import RULES, Costs, run_rule

FREE = Costs(0.0, 0.0)


def _bars(rows):
    idx = pd.bdate_range("2024-01-02", periods=len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_vb_close_fills_at_trigger_and_exits_at_close():
    # prior range 2 -> trigger = open 100 + 1 = 101; high 103 reaches it; close 102
    b = _bars([[100, 101, 99, 100], [100, 101, 99, 100], [100, 103, 99.5, 102]])
    trades, daily = run_rule(b, "vb_close", FREE)
    assert len(trades) == 1
    assert trades[0].net_return == pytest.approx(102 / 101 - 1)
    assert daily.iloc[2] == pytest.approx(102 / 101 - 1)


def test_vb_trigger_is_measured_from_todays_open():
    # a gap up moves the trigger with it: open 105 + 0.5 x 2 = 106
    b = _bars([[100, 101, 99, 100], [100, 101, 99, 100], [105, 106, 104, 104.5]])
    trades, _ = run_rule(b, "vb_close", FREE)
    assert trades[0].net_return == pytest.approx(104.5 / 106 - 1)


def test_no_trade_when_trigger_not_reached():
    b = _bars([[100, 101, 99, 100], [100, 101, 99, 100], [100, 100.9, 99, 100.5]])
    trades, daily = run_rule(b, "vb_close", FREE)
    assert trades == [] and (daily == 0).all()


def test_costs_reduce_return():
    b = _bars([[100, 101, 99, 100], [100, 101, 99, 100], [100, 103, 99.5, 102]])
    gross = run_rule(b, "vb_close", FREE)[0][0].net_return
    net = run_rule(b, "vb_close", Costs(3, 3))[0][0].net_return
    assert net < gross


def test_oops_buys_at_prior_low():
    b = _bars([[100, 101, 99, 100], [100, 101, 99, 100], [98, 100, 97.5, 99.5]])
    trades, _ = run_rule(b, "oops", FREE)
    assert trades[0].net_return == pytest.approx(99.5 / 99 - 1)


def test_smash_bailout_exits_at_first_profitable_open():
    b = _bars([[100, 101, 99, 100],
               [100, 100.5, 98, 98.5],          # smash day: close 98.5 < prior low 99
               [98.6, 100.8, 98.4, 99.0],       # buy stop at 100.5 hit; stop 98 not touched
               [101, 102, 100, 101.5]])          # open 101 > entry 100.5 -> bailout at open
    trades, daily = run_rule(b, "smash", FREE)
    assert len(trades) == 1
    assert trades[0].net_return == pytest.approx(101 / 100.5 - 1)
    assert (1 + daily).prod() - 1 == pytest.approx(101 / 100.5 - 1)


def test_same_day_stop_is_worst_case_unless_optimistic():
    b = _bars([[100, 101, 99, 100], [100, 100.5, 98, 98.5], [98.6, 100.8, 97.9, 99.0], [101, 102, 100, 101.5]])
    worst = run_rule(b, "smash", FREE)[0][0]
    best = run_rule(b, "smash", FREE, optimistic=True)[0][0]
    assert worst.net_return == pytest.approx(98 / 100.5 - 1)
    assert best.net_return == pytest.approx(101 / 100.5 - 1)


@pytest.mark.parametrize("rule", RULES)
def test_no_look_ahead(rule):
    """A trade decided on session i must not change when later sessions change."""
    rng = np.random.default_rng(1)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.012, 400))
    o = c * (1 + rng.normal(0, 0.004, 400))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, 400)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, 400)))
    b = _bars(np.column_stack([o, h, lo, c]).tolist())
    cut = 300
    full = [t for t in run_rule(b, rule)[0] if t.exit <= b.index[cut - 1]]
    b2 = b.copy()
    b2.iloc[cut:] = b2.iloc[cut:] * 1.5          # change the future
    trunc = [t for t in run_rule(b2, rule)[0] if t.exit <= b.index[cut - 1]]
    assert [(t.entry, t.exit, round(t.net_return, 12)) for t in full] == \
           [(t.entry, t.exit, round(t.net_return, 12)) for t in trunc]

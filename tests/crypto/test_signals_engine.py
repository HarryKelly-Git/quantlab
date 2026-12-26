"""Offline tests on synthetic prices: point-in-time safety, execution order, costs, stops and targets."""
import numpy as np
import pandas as pd
import pytest

from quantlab.crypto import engine, signals, youtube


def synthetic(n=900, seed=1, cols=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n, freq="D")
    c = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.03, (n, cols)) + 0.01 * np.sin(np.arange(n) / 40)[:, None], axis=0))
    return pd.DataFrame(c, index=idx, columns=[f"S{i}" for i in range(cols)])


def ohlc(n=900, seed=1):
    rng = np.random.default_rng(seed)
    c = synthetic(n, seed).iloc[:, 0]
    o = c.shift(1).fillna(c.iloc[0]) * (1 + rng.normal(0, 0.002, n))
    hi, lo = np.maximum(o, c) * (1 + rng.uniform(0, 0.02, n)), np.minimum(o, c) * (1 - rng.uniform(0, 0.02, n))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c})


@pytest.mark.parametrize("name", list(signals.RULES))
def test_part_a_signals_are_truncation_invariant(name):
    c = synthetic(cols=2)
    full = signals.RULES[name](c)
    for cut in (380, 500, 701, 899):
        pd.testing.assert_frame_equal(signals.RULES[name](c.iloc[:cut]), full.iloc[:cut])


@pytest.mark.parametrize("name", list(youtube.RULES))
def test_youtube_rules_are_truncation_invariant(name):
    d, fn = ohlc(), youtube.RULES[name][0]
    full = fn(d)
    for cut in (300, 455, 601, 850):
        part = fn(d.iloc[:cut])
        for f, v in vars(part).items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(v, getattr(full, f)[:cut], err_msg=f"{name}.{f}")


def test_every_youtube_rule_can_trade_both_ways():
    hits = {k: [0, 0] for k in youtube.RULES}
    for seed in range(8):
        d = ohlc(3000, seed)
        for k, (fn, *_rest) in youtube.RULES.items():
            r = fn(d)
            hits[k][0] += int(r.entry_l.sum())
            hits[k][1] += int(r.entry_s.sum())
    assert all(a > 0 and b > 0 for a, b in hits.values()), hits


def test_donchian_state_enters_on_a_new_high_and_leaves_at_the_midpoint():
    c = pd.DataFrame({"x": [10, 9, 8, 9, 11, 12, 11, 10.4, 9.9, 9.5]}, dtype="float64")
    s = signals.donchian_state(c, 3)["x"].tolist()
    # bar 4 is the 3-bar high. Mid at bar 5 = (12+9)/2 = 10.5, at bar 6 = 11.5, so the close of 11 at bar 6 leaves.
    assert s == [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]


def test_c1_weight_never_exceeds_one_and_is_zero_before_history():
    w = signals.c1_donchian_ensemble(synthetic(cols=3))
    assert w.to_numpy().min() >= 0 and w.to_numpy().max() <= 1
    assert (w.iloc[:90] == 0).all().all()


def test_weights_engine_fills_at_next_open_and_charges_cost():
    o = np.array([[100.0], [110.0], [120.0]])
    c = np.array([[105.0], [115.0], [130.0]])
    run = engine.run_weights(o, c, np.array([[1.0], [1.0], [1.0]]), cost=0.01)
    units = 1.0 / (110 * 1.01)
    assert run.equity[0, 0] == 1.0                                        # nothing on the signal bar itself
    assert run.equity[1, 0] == pytest.approx(units * 115)
    assert run.equity[2, 0] == pytest.approx(units * 130)
    assert run.trades[0] == 1


def test_weights_engine_never_borrows_and_respects_the_band():
    c = synthetic(400, cols=2).to_numpy()
    o = np.vstack([c[:1], c[:-1]])
    run = engine.run_weights(o, c, np.full((400, 2), 0.5), cost=0.003)
    assert run.weights.sum(axis=1).max() <= 1 + 1e-9
    assert run.trades[0] < 60                                             # drift below 5% is not traded
    late = engine.run_weights(o, c, np.full((400, 2), 0.5), cost=0.003, delay=2)
    assert late.equity[1, 0] == 1.0 and late.equity[2, 0] != 1.0


def _rule(n, **kw):
    z = np.zeros(n, dtype=bool)
    e = z.copy()
    e[0] = True
    return engine.Rule(**{"entry_l": e, "entry_s": z, **kw})


def bars(*rows):
    a = np.array(rows, dtype="float64")
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def test_stop_fills_before_target_and_gaps_fill_at_the_open():
    n, stop = 4, np.full(4, 90.0)
    both = bars((100, 100, 100, 100), (100, 130, 85, 120), (120, 121, 119, 120), (1, 1, 1, 1))
    r = engine.run_trades(*both, _rule(n, stop_l=stop, target_r=2.0), 0.0, allow_short=False)
    assert r.trades[0]["why"] == "stop" and r.trades[0]["ret"] == pytest.approx(-0.10)
    gap = bars((100, 100, 100, 100), (100, 105, 95, 100), (80, 82, 78, 81), (81, 81, 81, 81))
    r = engine.run_trades(*gap, _rule(n, stop_l=stop, target_r=9.0), 0.0, allow_short=False)
    assert r.trades[0]["ret"] == pytest.approx(-0.20)
    win = bars((100, 100, 100, 100), (100, 105, 95, 100), (100, 121, 99, 110), (81, 81, 81, 81))
    r = engine.run_trades(*win, _rule(n, stop_l=stop, target_r=2.0), 0.0, allow_short=False)
    assert r.trades[0]["why"] == "target" and r.trades[0]["ret"] == pytest.approx(0.20)


def test_shorts_profit_from_falls_pay_costs_and_need_permission():
    z = np.zeros(4, dtype=bool)
    e, x = z.copy(), z.copy()
    e[0], x[2] = True, True
    rule = engine.Rule(entry_l=z, entry_s=e, exit_s=x)
    px = bars((100, 100, 100, 100), (100, 100, 90, 90), (90, 90, 80, 80), (80, 80, 80, 80))
    assert engine.run_trades(*px, rule, 0.0, allow_short=False).trades == []
    assert engine.run_trades(*px, rule, 0.0, allow_short=True).trades[0]["ret"] == pytest.approx(0.20)
    assert engine.run_trades(*px, rule, 0.01, allow_short=True).trades[0]["ret"] == pytest.approx(0.20 - 0.01 - 0.008)


def test_shuffling_scenarios_match_single_runs():
    c = synthetic(500, cols=2)
    o = c.shift(1).bfill()
    t = signals.c3_mom28(c).to_numpy() * 0.5
    single = engine.run_weights(o.to_numpy(), c.to_numpy(), t, 0.003).equity[:, 0]
    stack = [np.repeat(x[..., None], 3, axis=2) for x in (o.to_numpy(), c.to_numpy(), t)]
    np.testing.assert_allclose(engine.run_weights(*stack, 0.003).equity[:, 2], single)

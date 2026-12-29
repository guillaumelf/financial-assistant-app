"""DCA backtest (fixed vs dynamic), proxies and projections — synthetic data, offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio import dca_backtest as bt

MONTHS = pd.date_range("2020-01-31", periods=6, freq="ME")


def _cfg() -> bt.BacktestConfig:
    return bt.parse_backtest_config(
        {
            "sleeves": {
                "Equity": {"ticker": "EQ"},
                "Fund": {"rate": 0.12},
                "Brown": {"brown_zone": "Z"},
                "Crypto": {"ticker": "BTC", "start": "2020-04-01"},
            }
        }
    )


def test_config_validation():
    cfg = _cfg()
    assert cfg.tickers == ("EQ", "BTC")
    assert cfg.proxies[3].start == pd.Timestamp("2020-04-01")
    with pytest.raises(ValueError, match="one of"):
        bt.parse_backtest_config({"sleeves": {"X": {"ticker": "A", "rate": 0.1}}})


def test_shipped_config_parses():
    cfg = bt.load_backtest_config()
    names = {p.sleeve for p in cfg.proxies}
    assert {"FTSE Global All Cap", "Enhanced Brown Portfolio", "Bitcoin"} <= names
    assert "Stock Picking" not in names


def test_sleeve_returns_proxies_and_start():
    days = pd.date_range("2019-12-02", "2020-06-30", freq="B")
    closes = pd.DataFrame({"EQ": np.linspace(100, 130, len(days)), "BTC": 10.0}, index=days)
    closes.loc[days < "2020-02-01", "EQ"] = np.nan  # EQ starts in February
    brown = {"Z": pd.Series(np.linspace(1, 2, len(days)), index=days)}
    rets = bt.sleeve_returns(_cfg(), closes, brown)
    assert list(rets.columns) == ["Equity", "Fund", "Brown", "Crypto"]
    assert rets["Fund"].iloc[0] == pytest.approx(1.12 ** (1 / 12) - 1)
    assert rets["Crypto"].loc[:"2020-03-31"].isna().all()  # not before its start
    assert rets["Crypto"].loc["2020-04-30"] == pytest.approx(0.0)
    assert bt.common_start(rets, _cfg()) == pd.Timestamp("2020-03-31")  # first EQ return


def test_fixed_and_dynamic_dca():
    # A rises 10%/month, B is flat; targets 50/50, 100 €/month.
    rets = pd.DataFrame({"A": 0.10, "B": 0.0}, index=MONTHS[:3])
    fixed = bt.simulate_dca(rets, {"A": 0.5, "B": 0.5}, 100.0, "fixed")
    assert fixed.value.iloc[0] == pytest.approx(50 * 1.1 + 50)
    assert fixed.invested.iloc[-1] == 300.0
    dyn = bt.simulate_dca(rets, {"A": 0.5, "B": 0.5}, 100.0, "dynamic")
    # Month 2: A = 55, B = 50, V = 105; shortfall B = 2.5 -> B 2.5 + 48.75, A 48.75.
    assert dyn.sleeves.iloc[1]["B"] == pytest.approx(50 + 2.5 + 48.75)
    assert dyn.sleeves.iloc[1]["A"] == pytest.approx((55 + 48.75) * 1.1)
    assert dyn.flows[0] == (pd.Timestamp("2020-01-01").date(), -100.0)


def test_late_sleeve_gets_money_only_from_its_start():
    rets = pd.DataFrame({"A": 0.0, "C": [np.nan, np.nan, 0.0]}, index=MONTHS[:3])
    for method in bt.METHODS:
        path = bt.simulate_dca(rets, {"A": 0.8, "C": 0.2}, 100.0, method)
        assert path.sleeves["C"].iloc[1] == 0.0
        assert path.sleeves["A"].iloc[1] == pytest.approx(200.0)
        assert path.sleeves["C"].iloc[2] > 0
    # Dynamic: C is 200 x 20% = 40 short before the deposit, then 20% of the other 60 €,
    # far more than its fixed 20 €.
    dyn = bt.simulate_dca(rets, {"A": 0.8, "C": 0.2}, 100.0, "dynamic")
    assert dyn.sleeves["C"].iloc[2] == pytest.approx(40.0 + 0.2 * 60.0)


def test_summary_and_compare_by_start():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2015-01-31", periods=72, freq="ME")
    rets = pd.DataFrame(
        {"A": rng.normal(0.01, 0.05, 72), "B": rng.normal(0.003, 0.01, 72)}, index=idx
    )
    _, table = bt.compare(rets, {"A": 0.6, "B": 0.4}, 500.0, initial=1000.0)
    assert set(table.index) == {"fixed", "dynamic"}
    assert (table["invested"] == 500 * 72 + 1000).all()
    assert (table["max_drawdown"] <= 0).all()
    assert np.isfinite(table["annual_return"]).all()
    by_start = bt.compare_by_start(rets, {"A": 0.6, "B": 0.4}, 500.0, list(idx[::12]))
    assert len(by_start) == 4  # starts with >= 36 months left
    assert by_start["edge"].to_numpy() == pytest.approx(
        (by_start["dynamic_return"] - by_start["fixed_return"]).to_numpy()
    )


def test_projection_percentiles_and_inflation():
    proj = bt.project(np.array([0.01]), 1000.0, 100.0, 12, n_paths=50)
    expected = 1000.0
    for _ in range(12):
        expected = (expected + 100) * 1.01
    assert proj.loc[12, "p50"] == pytest.approx(expected)
    assert proj.loc[12, "invested"] == 2200.0
    real = bt.project(np.array([0.01]), 1000.0, 100.0, 12, n_paths=50, inflation=0.02)
    assert real.loc[12, "p50"] == pytest.approx(expected / 1.02)
    spread = bt.project(np.array([-0.05, 0.0, 0.06]), 1000.0, 100.0, 60, n_paths=500)
    assert (spread["p10"] <= spread["p50"]).all() and (spread["p50"] <= spread["p90"]).all()
    with pytest.raises(ValueError):
        bt.project(np.array([np.nan]), 1.0, 1.0, 12)

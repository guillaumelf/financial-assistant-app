"""Enhanced Brown Portfolio engine: config rules, grid, vectorised backtest, ranking."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.analytics import brown as b
from src.analytics.macro_quadrants import X_COL, Y_COL, Quadrant

RAW = json.loads(b.BROWN_CONFIG_PATH.read_text(encoding="utf-8"))
CFG = b.parse_brown_config(RAW)
Q = list(b.QUADRANTS)


# ---------------------------------------------------------------------------
# Config & rules
# ---------------------------------------------------------------------------


def test_shipped_config_respects_every_rule_for_every_grid_point():
    gold, bonds = CFG.asset_keys.index("GOLD"), CFG.asset_keys.index("LONG_BONDS")
    grid = b.strategy_grid(CFG)
    assert len(grid) == 4**4 * 3 * 3 * 3  # x 3 gold-filter variants
    for spec in grid:
        w = spec.state_weights(CFG)  # normal and gold-filtered rows
        assert np.allclose(w.sum(axis=1), 1.0)
        assert (w >= 0).all()
        assert not ((w[:, gold] > 0) & (w[:, bonds] > 0)).any()  # never gold AND long bonds
        for qi, quadrant in enumerate(Q):
            for asset in CFG.quadrants[quadrant].avoid:
                assert w[qi, CFG.asset_keys.index(asset)] == 0.0
                assert w[qi + 4, CFG.asset_keys.index(asset)] == 0.0


def test_quadrant_priorities_match_the_user_rules():
    spec = b.StrategySpec(priority=(0.7, 0.7, 0.7, 0.7), mix=(1.0, 0.5, 0.5, 1.0))
    w = pd.DataFrame(spec.weights(CFG), index=Q, columns=CFG.asset_keys)
    assert w.loc[Quadrant.DISINFLATIONARY_BOOM].idxmax() == "NDX2X"
    assert w.loc[Quadrant.DISINFLATIONARY_BOOM, "CASH"] == 0.0
    assert w.loc[Quadrant.INFLATIONARY_BOOM, ["GOLD", "SPX"]].sum() == pytest.approx(0.7)
    assert w.loc[Quadrant.INFLATIONARY_BOOM, "LONG_BONDS"] == 0.0
    assert w.loc[Quadrant.INFLATIONARY_BUST, ["ENERGY", "CASH"]].sum() >= 0.7
    assert w.loc[Quadrant.DEFLATIONARY_BUST].idxmax() == "LONG_BONDS"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda r: r["quadrants"]["Inflationary Boom"]["remainder"].update({"LONG_BONDS": 0.0}),
            "avoided",
        ),
        (
            lambda r: r["quadrants"]["Deflationary Bust"].update(
                {"avoid": ["NDX2X", "ENERGY"], "remainder": {"CASH": 0.5, "GOLD": 0.5}}
            ),
            "cannot be held together",
        ),
        (
            lambda r: r["quadrants"]["Deflationary Bust"]["remainder"].update({"CASH": 0.9}),
            "sum to 1",
        ),
        (
            lambda r: r["quadrants"]["Disinflationary Boom"].update({"priority": ["XYZ"]}),
            "unknown assets",
        ),
        (lambda r: r.update({"priority_shares": [0.0, 0.5]}), "priority_shares"),
    ],
)
def test_invalid_configs_are_rejected(mutate, message):
    raw = copy.deepcopy(RAW)
    mutate(raw)
    with pytest.raises(b.BrownConfigError, match=message):
        b.parse_brown_config(raw)


def test_restrict_to_observed_collapses_unvisited_quadrants():
    grid = b.strategy_grid(CFG)
    observed = {0, 1, 2}  # deflationary bust never seen
    kept = b.restrict_to_observed(grid, CFG, observed)
    assert len(kept) == 4**3 * 3 * 3 * 3
    d_priority, _ = b.default_spec_values(CFG)
    assert {s.priority[3] for s in kept} == {d_priority[3]}
    assert "D-Bust 70%" in kept[0].label() and "I-Bust" in kept[0].label()


# ---------------------------------------------------------------------------
# Simulation maths
# ---------------------------------------------------------------------------


def test_simulate_single_asset_compounds_returns_minus_initial_cost():
    weights = np.zeros((1, 4, 2))
    weights[0, :, 0] = 1.0
    returns = np.array([[0.10, 0.0], [-0.05, 0.0]])
    paths = b.simulate_weights(weights, np.zeros(3, dtype=int), returns, cost_rate=0.001)
    assert paths[0, 0] == 1.0
    assert paths[0, 1] == pytest.approx(0.999 * 1.10)
    assert paths[0, 2] == pytest.approx(0.999 * 1.10 * 0.95)  # no turnover after month 1


def test_simulate_rebalances_drift_and_pays_turnover_on_regime_change():
    weights = np.zeros((1, 4, 2))
    weights[0, 0] = [0.5, 0.5]
    weights[0, 1] = [0.0, 1.0]
    returns = np.array([[1.0, 0.0], [0.0, 0.0]])  # asset A doubles in month 1
    regime = np.array([0, 1, 1])
    paths = b.simulate_weights(weights, regime, returns, cost_rate=0.01)
    v1 = 0.99 * 1.5
    assert paths[0, 1] == pytest.approx(v1)
    # Drifted weights (2/3, 1/3) -> target (0, 1): turnover 4/3.
    assert paths[0, 2] == pytest.approx(v1 * (1 - 0.01 * 4 / 3))


def test_regime_read_at_month_end_drives_the_next_month_only():
    # Asset 0 gains 10% in month 1; regime 1 (all in asset 1) is read at month-end 1.
    weights = np.zeros((1, 4, 2))
    weights[0, 0, 0] = 1.0
    weights[0, 1, 1] = 1.0
    returns = np.array([[0.10, 0.0], [0.10, 0.0]])
    paths = b.simulate_weights(weights, np.array([0, 1, 1]), returns, cost_rate=0.0)
    assert paths[0].tolist() == pytest.approx([1.0, 1.1, 1.1])


def test_path_metrics_known_values():
    dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-31", "2020-07-31", "2021-01-31"]))
    values = np.array([[1.0, 0.8, 1.21]])
    m = b.path_metrics(values, dates, np.zeros(2)).iloc[0]
    years = (dates[-1] - dates[0]).days / 365.25
    assert m["cagr_pct"] == pytest.approx((1.21 ** (1 / years) - 1) * 100)
    assert m["max_drawdown_pct"] == pytest.approx(-20.0)
    assert m["calmar"] == pytest.approx(m["cagr_pct"] / 20.0)
    assert m["total_return_pct"] == pytest.approx(21.0)


# ---------------------------------------------------------------------------
# Monthly alignment
# ---------------------------------------------------------------------------


def daily_ratios(days: pd.DatetimeIndex, x: list[float], y: list[float]) -> pd.DataFrame:
    return pd.DataFrame({X_COL: x, Y_COL: y}, index=days)


def test_align_inputs_starts_when_everything_is_known_and_keeps_partial_month():
    days = pd.bdate_range("2024-01-01", "2024-05-15")
    n = len(days)
    assets = pd.DataFrame({k: np.linspace(100, 120, n) for k in CFG.asset_keys}, index=days)
    assets.loc[:"2024-02-10", "NDX2X"] = np.nan  # QLD listed later
    bench = pd.Series(np.linspace(400, 440, n), index=days)
    x = [np.nan] * 10 + [5.0] * (n - 10)
    ratios = daily_ratios(days, x, [-3.0] * n)
    inputs = b.align_inputs(assets, bench, ratios, {"Equities": "SPY"})
    assert inputs.closes.index[0] == pd.Timestamp("2024-02-29")  # first complete month-end
    assert inputs.closes.index[-1] == pd.Timestamp("2024-05-15")  # partial current month
    assert set(inputs.regimes["quadrant"]) == {Quadrant.DISINFLATIONARY_BOOM}
    assert inputs.daily_regime["quadrant"] == Quadrant.DISINFLATIONARY_BOOM


# ---------------------------------------------------------------------------
# End-to-end ranking on synthetic markets
# ---------------------------------------------------------------------------


def synthetic_inputs(
    quadrants: list[Quadrant],
    asset_returns: dict[str, list[float]],
    real_rate: list[float] | None = None,
) -> b.BrownInputs:
    dates = pd.date_range("2015-01-31", periods=len(quadrants), freq="ME")
    closes = pd.DataFrame(index=dates)
    for key in CFG.asset_keys:
        r = asset_returns.get(key, [0.0] * (len(dates) - 1))
        closes[key] = 100 * np.cumprod([1.0, *(1 + np.array(r))])
    closes["BENCHMARK"] = closes["SPX"]
    regimes = pd.DataFrame({X_COL: 1.0, Y_COL: 1.0, "quadrant": quadrants}, index=dates)
    daily = pd.Series(
        {"date": dates[-1], X_COL: -1.0, Y_COL: 1.0, "quadrant": Quadrant.INFLATIONARY_BUST}
    )
    rates = None
    if real_rate is not None:
        real = pd.Series(real_rate, index=dates)
        rates = pd.DataFrame(
            {
                b.NOMINAL_COL: real + 2.0,
                b.CPI_COL: 2.0,
                b.REAL_COL: real,
                b.REAL_PREV_COL: real.shift(CFG.gold_filter.lookback_months),
            }
        )
    return b.BrownInputs(closes, regimes, daily, {}, rates)


def test_run_brown_ranks_by_calmar_and_recommends_for_todays_quadrant():
    n = 30
    quadrants = [Quadrant.DISINFLATIONARY_BOOM] * 15 + [Quadrant.INFLATIONARY_BUST] * 15
    rng = np.random.default_rng(5)
    returns = {
        "NDX2X": list(np.r_[rng.normal(0.03, 0.02, 14), rng.normal(-0.04, 0.02, 15)]),
        "SPX": list(rng.normal(0.01, 0.03, n - 1)),
        "LONG_BONDS": list(rng.normal(0.0, 0.01, n - 1)),
        "ENERGY": list(rng.normal(0.01, 0.04, n - 1)),
        "CASH": [0.002] * (n - 1),
        "GOLD": list(rng.normal(0.005, 0.02, n - 1)),
    }
    res = b.run_brown(CFG, synthetic_inputs(quadrants, returns))
    assert res.unobserved == [Quadrant.INFLATIONARY_BOOM, Quadrant.DEFLATIONARY_BUST]
    assert len(res.specs) == 4 * 4 * 3  # D-Boom share x I-Bust share x I-Bust mix
    top = res.metrics.iloc[0]
    assert top["id"] == res.winner and top["rank"] == 1
    assert (res.metrics["calmar"].diff().dropna() <= 1e-12).all()  # sorted by Calmar
    assert res.equity().iloc[0] == CFG.initial_capital
    assert res.benchmark.iloc[-1] == pytest.approx(
        CFG.initial_capital * res.inputs.closes["SPX"].iloc[-1] / 100
    )
    reco = res.recommendation().set_index("ticker")["weight_pct"]
    assert reco.sum() == pytest.approx(100.0)
    assert reco["IEF"] == 0.0 and reco["QLD"] == 0.0  # avoided in an inflationary bust
    hist = res.allocation_history()
    assert hist.loc[hist.index[0], CFG.labels["NDX2X"]] > 0
    assert hist.iloc[-1][CFG.labels["NDX2X"]] == 0.0
    counts = b.regime_counts(res.inputs.regimes)
    assert counts.to_dict() == {
        "Disinflationary Boom": 15,
        "Inflationary Boom": 0,
        "Inflationary Bust": 15,
        "Deflationary Bust": 0,
    }


def test_run_brown_needs_a_year_of_data():
    with pytest.raises(ValueError, match="13 month-ends"):
        b.run_brown(CFG, synthetic_inputs([Quadrant.INFLATIONARY_BOOM] * 6, {}))


# ---------------------------------------------------------------------------
# Real-rate gold filter
# ---------------------------------------------------------------------------


def test_state_weights_move_gold_to_cash_when_filtered():
    spec = b.StrategySpec((0.7,) * 4, (1.0, 0.5, 0.5, 1.0), b.GoldFilter.FALLING)
    w = spec.state_weights(CFG)
    gold, cash = CFG.asset_keys.index("GOLD"), CFG.asset_keys.index("CASH")
    ib = b.QUADRANTS.index(Quadrant.INFLATIONARY_BOOM)
    assert w[ib, gold] == pytest.approx(0.35)
    assert w[ib + 4, gold] == 0.0
    assert w[ib + 4, cash] == pytest.approx(w[ib, cash] + 0.35)
    assert "gold filter: falling" in spec.label()


def test_monthly_real_rates_use_published_cpi_and_skip_missing_prints():
    days = pd.bdate_range("2023-01-02", "2024-06-14")
    nominal = pd.Series(4.0, index=days)
    cpi_months = pd.date_range("2022-01-01", "2024-05-01", freq="MS")
    cpi = pd.Series(100.0 * 1.03 ** (np.arange(len(cpi_months)) / 12), index=cpi_months)
    cpi.loc["2023-12-01"] = 130.0  # inflation spike printed for December 2023
    cpi = cpi.drop(pd.Timestamp("2024-02-01"))  # missing print (shutdown)
    rates = b.monthly_real_rates(nominal, cpi, lag_months=1, lookback_months=6)
    yoy_dec = (130.0 / cpi.loc["2022-12-01"] - 1) * 100
    # December's print is only known in January.
    assert rates.loc[pd.Period("2023-12", "M"), b.CPI_COL] == pytest.approx(3.0, abs=0.01)
    assert rates.loc[pd.Period("2024-01", "M"), b.CPI_COL] == pytest.approx(yoy_dec)
    # February's print is missing: March keeps January's inflation.
    assert rates.loc[pd.Period("2024-03", "M"), b.CPI_COL] == pytest.approx(
        rates.loc[pd.Period("2024-02", "M"), b.CPI_COL]
    )
    assert rates.index[-1] == pd.Period("2024-06", "M")  # partial current month
    assert rates[b.REAL_COL].iloc[-1] == pytest.approx(4.0 - rates[b.CPI_COL].iloc[-1])
    assert rates[b.REAL_PREV_COL].iloc[-1] == pytest.approx(rates[b.REAL_COL].iloc[-7])


def test_gold_blocked_variants():
    gf = CFG.gold_filter
    rates = pd.DataFrame(
        {b.REAL_COL: [0.5, 2.0, 1.0, np.nan], b.REAL_PREV_COL: [1.0, 1.0, np.nan, 0.0]}
    )
    assert b.gold_blocked(rates, b.GoldFilter.NONE, gf).tolist() == [False] * 4
    assert b.gold_blocked(rates, b.GoldFilter.FALLING, gf).tolist() == [False, True, False, False]
    assert b.gold_blocked(rates, b.GoldFilter.LOW, gf).tolist() == [False, True, True, False]


def test_filtered_gold_goes_to_cash_in_backtest_and_recommendation():
    n = 30
    quadrants = [Quadrant.INFLATIONARY_BOOM] * 15 + [Quadrant.INFLATIONARY_BUST] * 15
    returns = {"GOLD": [-0.03] * (n - 1), "CASH": [0.003] * (n - 1), "SPX": [0.01] * (n - 1)}
    real = list(np.linspace(0.0, 3.0, n))  # rising real rate, above 1% at the end
    res = b.run_brown(CFG, synthetic_inputs(quadrants, returns, real))
    assert len(res.specs) == 4 * 3 * 4 * 3 * 3
    assert res.winner_spec().gold_filter is not b.GoldFilter.NONE  # gold only loses here
    assert res.gold_blocked_now()
    reco = res.recommendation().set_index("ticker")["weight_pct"]
    assert reco["GLD"] == 0.0 and reco.sum() == pytest.approx(100.0)
    assert res.allocation_history()[CFG.labels["GOLD"]].iloc[-1] == 0.0


def test_without_rate_data_only_unfiltered_strategies_run():
    quadrants = [Quadrant.INFLATIONARY_BOOM] * 20
    res = b.run_brown(CFG, synthetic_inputs(quadrants, {}))
    assert {s.gold_filter for s in res.specs} == {b.GoldFilter.NONE}
    assert not res.gold_blocked_now()


@pytest.mark.parametrize(
    ("gold_filter", "message"),
    [
        ({"variants": ["none", "sometimes"]}, "gold_filter"),
        ({"variants": ["falling"]}, "must include 'none'"),
        ({"redirect_to": "LONG_BONDS"}, "exclusive"),
        ({"redirect_to": "XYZ"}, "redirect_to"),
    ],
)
def test_invalid_gold_filter_rejected(gold_filter, message):
    raw = copy.deepcopy(RAW)
    raw["gold_filter"].update(gold_filter)
    with pytest.raises(b.BrownConfigError, match=message):
        b.parse_brown_config(raw)

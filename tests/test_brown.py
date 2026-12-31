"""Enhanced Brown Portfolio engine: config rules, grids, taxed backtest, ranking."""

from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from src.analytics import brown as b
from src.analytics.macro_quadrants import X_COL, Y_COL, Quadrant

RAW = json.loads(b.BROWN_CONFIG_PATH.read_text(encoding="utf-8"))
ZONES = b.zone_names(RAW)
SHIPPED = {zone: b.parse_brown_config(RAW, zone) for zone in ZONES}
US = SHIPPED["United States"]
GLOBAL = SHIPPED["Global (EUR)"]
# The weight maths below is checked on exact weights; the 5% rounding has its own tests.
CFG = dataclasses.replace(US, weight_step=0.0)
FRICTIONLESS = dataclasses.replace(CFG, cost_rate=0.0, tax_rate=0.0)
Q = list(b.QUADRANTS)
# Mix x split combinations: US = 3 gold/equity splits x 3 Nasdaq x2 weights x 3 energy/cash
# splits; Global = no Nasdaq x2.
N_MIX = {"United States": 27, "Global (EUR)": 9}
N_RULES = 6  # month, quarter, year, quadrant change, target move >= 5 / >= 10 pts
N_GOLD = 4  # gold trend filter off / on x caps none / 40%


# ---------------------------------------------------------------------------
# Config, rules & grids
# ---------------------------------------------------------------------------


def all_weight_sets(spec: b.StrategySpec, cfg: b.BrownConfig = CFG) -> np.ndarray:
    if spec.weighting is b.Weighting.FIXED:
        return spec.weights(cfg)[None]
    lo, hi = spec.share_range  # exact weights are linear in the share: both ends + a sweep
    return np.stack([spec.quadrant_weights(cfg, [s] * 4) for s in np.linspace(lo, hi, 12)])


IBOOM = list(Q).index(Quadrant.INFLATIONARY_BOOM)


def us_quadrants(raw: dict) -> dict:
    return raw["zones"]["United States"]["quadrants"]


@pytest.mark.parametrize("zone", ZONES)
def test_shipped_config_respects_every_rule_for_every_grid_point(zone):
    cfg = SHIPPED[zone]  # rounded to 5% steps, as simulated
    keys = cfg.asset_keys
    gold, bonds = keys.index("GOLD"), keys.index("LONG_BONDS")
    grid = b.strategy_grid(cfg)
    fixed = [s for s in grid if s.weighting is b.Weighting.FIXED]
    dynamic = [s for s in grid if s.weighting is b.Weighting.DYNAMIC]
    n_mix = N_MIX[zone]
    # shares^quadrants x mixes x gold rules x rebalancing rules
    assert len(fixed) == 4**4 * n_mix * N_GOLD * N_RULES
    assert len(dynamic) == 2 * 2 * 3 * n_mix * N_GOLD * N_RULES  # min x max x scale x ...
    # Weights do not depend on the rebalancing rule: check each weight set once.
    unique = dict.fromkeys(dataclasses.replace(s, rebalance=b.Rebalance.MONTHLY) for s in grid)
    for spec in unique:
        for w in all_weight_sets(spec, cfg):
            assert np.allclose(w.sum(axis=1), 1.0)
            assert (w >= 0).all() and (w < 1).all()  # never 100% in one asset
            assert np.allclose(w / 0.05, np.round(w / 0.05))  # multiples of 5%
            assert not ((w[:, gold] > 0) & (w[:, bonds] > 0)).any()  # never gold AND bonds
            held = w[w > 0]
            assert (held >= cfg.min_weight - 1e-9).all()  # never less than 5% on a held asset
            if "NDX2X" in keys:
                assert w[IBOOM, keys.index("NDX2X")] <= 0.10 + 1e-9  # Nasdaq x2 cap
            assert (w[:, gold] <= spec.gold_cap + 1e-9).all()  # gold cap
            for qi, quadrant in enumerate(Q):
                for asset in cfg.quadrants[quadrant].avoid:
                    assert w[qi, keys.index(asset)] == 0.0


def test_quadrant_priorities_match_the_user_rules():
    spec = b.StrategySpec(mix=(1.0, 0.5, 0.5, 1.0), priority=(0.7, 0.7, 0.7, 0.7))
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
            lambda r: us_quadrants(r)["Inflationary Boom"]["remainder"].update({"LONG_BONDS": 0.0}),
            "avoided",
        ),
        (
            lambda r: us_quadrants(r)["Deflationary Bust"].update(
                {"avoid": ["NDX2X", "ENERGY"], "remainder": {"CASH": 0.5, "GOLD": 0.5}}
            ),
            "cannot be held together",
        ),
        (
            lambda r: us_quadrants(r)["Deflationary Bust"]["remainder"].update({"CASH": 0.9}),
            "sum to 1",
        ),
        (
            lambda r: us_quadrants(r)["Disinflationary Boom"].update({"priority": ["XYZ"]}),
            "unknown assets",
        ),
        (lambda r: r.update({"priority_shares": [0.5, 1.0]}), "never 100%"),
        (lambda r: r.update({"tax_rate": 1.2}), "tax_rate"),
        (lambda r: r.update({"rebalancing": ["weekly"]}), "rebalancing"),
        (lambda r: r["dynamic"].update({"min_shares": [0.9]}), "min_share below"),
        (lambda r: r.update({"weight_step": 0.03}), "weight_step"),
        (lambda r: r.update({"weight_step": 0.1}), "cannot exceed min_weight"),
        (
            lambda r: r["zones"]["Global (EUR)"]["assets"]["GOLD"].update(
                {"history": {"blend": {"GLD": 0.5}}}
            ),
            "GOLD history",
        ),
        (lambda r: r["zones"]["Global (EUR)"].update({"benchmark": {"asset": "X"}}), "benchmark"),
    ],
)
def test_invalid_configs_are_rejected(mutate, message):
    raw = copy.deepcopy(RAW)
    mutate(raw)
    with pytest.raises(b.BrownConfigError, match=message):
        for zone in ZONES:
            b.parse_brown_config(raw, zone)


def test_restrict_to_observed_collapses_unvisited_quadrants():
    n_mix = N_MIX["United States"]
    grid = b.strategy_grid(CFG)
    kept = b.restrict_to_observed(grid, CFG, observed={0, 1, 2})  # deflationary bust unseen
    fixed = [s for s in kept if s.weighting is b.Weighting.FIXED]
    assert len(fixed) == 4**3 * n_mix * N_GOLD * N_RULES
    assert {s.priority[3] for s in fixed} == {b.default_spec_values(CFG)[0][3]}
    # Dynamic: nothing to collapse.
    assert len(kept) - len(fixed) == 2 * 2 * 3 * n_mix * N_GOLD * N_RULES
    # Inflationary bust unseen too: its energy/T-bills split collapses to the middle value.
    kept = b.restrict_to_observed(grid, CFG, observed={0, 1})
    assert {s.mix[2] for s in kept} == {0.5}


def test_labels_are_readable():
    fixed = b.StrategySpec(
        (1.0, 0.7, 0.3, 1.0), b.Rebalance.QUARTERLY, priority=(0.4, 0.85, 0.85, 0.7)
    )
    assert fixed.label() == (
        "D-Boom 40% | I-Boom 85% | I-Bust 85% | D-Bust 70% · mix I-Boom 70%/30%, "
        "I-Bust 30%/70% · every 3 months"
    )
    dyn = b.StrategySpec(
        (1.0, 0.5, 0.5, 1.0), b.Rebalance.ON_CHANGE, b.Weighting.DYNAMIC, (), (0.3, 0.85), 20
    )
    assert dyn.label().startswith("Dynamic 30%→85% (scale 20%)")
    assert dyn.label().endswith("on quadrant change")


# ---------------------------------------------------------------------------
# Dynamic (coordinate-driven) weighting
# ---------------------------------------------------------------------------


def test_corner_intensity_is_zero_on_axes_and_grows_towards_corners():
    x = np.array([0.0, 30.0, 10.0, 20.0, 60.0])
    y = np.array([30.0, 0.0, 10.0, -20.0, 60.0])
    i = b.corner_intensity(x, y, 20)
    assert i[0] == 0.0 and i[1] == 0.0
    assert i[2] < i[3] < i[4] < 1.0
    assert i[3] == pytest.approx(np.tanh(1.0) ** 2)  # sign of the coordinates is irrelevant


def test_dynamic_share_moves_between_its_bounds():
    spec = b.StrategySpec(
        (1.0, 0.5, 0.5, 1.0), weighting=b.Weighting.DYNAMIC, share_range=(0.3, 0.85), scale_pct=10
    )
    q = np.array([0, 0])
    x, y = np.array([0.1, 80.0]), np.array([40.0, 80.0])
    share = spec.priority_share(q, x, y)
    assert share[0] == pytest.approx(0.3, abs=0.01)  # next to the Y axis
    assert share[1] == pytest.approx(0.85, abs=0.001)  # deep in the corner
    targets = spec.targets(CFG, q, x, y)
    ndx = CFG.asset_keys.index("NDX2X")
    assert targets[:, ndx] == pytest.approx(share)  # single-asset priority sleeve
    assert np.allclose(targets.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Rebalancing calendar
# ---------------------------------------------------------------------------


def test_rebalance_masks():
    dates = pd.date_range("2020-01-31", periods=14, freq="ME")
    q = np.array([0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 3, 3])
    monthly = b.rebalance_mask(b.Rebalance.MONTHLY, dates, q)
    quarterly = b.rebalance_mask(b.Rebalance.QUARTERLY, dates, q)
    yearly = b.rebalance_mask(b.Rebalance.YEARLY, dates, q)
    change = b.rebalance_mask(b.Rebalance.ON_CHANGE, dates, q)
    assert monthly.all()
    assert list(dates[quarterly].month) == [1, 3, 6, 9, 12]  # the first month buys
    assert list(dates[yearly].month) == [1, 12]
    assert list(np.flatnonzero(change)) == [0, 2, 5, 7, 12]
    with pytest.raises(ValueError, match="target_move_mask"):
        b.rebalance_mask(b.Rebalance.TARGET_MOVE_5, dates, q)


def test_target_move_mask_trades_once_a_target_has_moved_by_the_threshold():
    # One asset's target, month by month: small moves accumulate since the last trade.
    gold = [0.40, 0.43, 0.46, 0.47, 0.29, 0.33, 0.33]
    targets = np.array([[[g, 1 - g] for g in gold]])  # (1, T, 2)
    five = b.target_move_mask(targets, 0.05)
    ten = b.target_move_mask(targets, 0.10)
    # 5 pts: 0.46 is 6 pts from 0.40 -> trade; 0.29 is 17 pts from 0.46 -> trade; 0.33 is 4.
    assert list(np.flatnonzero(five[0])) == [0, 2, 4]
    assert list(np.flatnonzero(ten[0])) == [0, 4]  # 0.47 is only 7 pts from 0.40
    exactly = np.array([[[0.40, 0.60], [0.45, 0.55], [0.40, 0.60]]])
    # "at least" 5 pts: rounded weights move in 5-point steps, one step is enough.
    assert list(b.target_move_mask(exactly, 0.05)[0]) == [True, True, True]
    assert list(b.target_move_mask(exactly, 0.10)[0]) == [True, False, False]
    assert b.Rebalance.TARGET_MOVE_10.threshold == 0.10
    assert b.Rebalance.MONTHLY.threshold is None


def test_simulate_accepts_per_strategy_trading_dates():
    targets = np.array([[[0.5, 0.5]] * 3, [[0.5, 0.5]] * 3])  # (2, 3, 2)
    returns = np.array([[0.10, 0.0], [0.0, 0.0]])
    mask = np.array([[True, False, False], [True, True, False]])
    out = b.simulate(targets, mask, returns, 0.01, 0.0)
    together = b.simulate(targets[:1], mask[0], returns, 0.01, 0.0)
    assert out.paths[0] == pytest.approx(together.paths[0])  # same as a shared mask
    # The second strategy pays the cost of trading back to 50/50 after the first month.
    drifted = 0.99 * 1.05
    assert out.costs[1] == pytest.approx(0.01 + 0.01 * 2 * (0.99 * 0.55 - drifted / 2))


# ---------------------------------------------------------------------------
# Simulation maths: costs, drift, French flat tax
# ---------------------------------------------------------------------------


def run(targets, returns, rebalance=None, cost=0.0, tax=0.0):
    targets = np.asarray(targets, dtype=float)[None]  # (1, T, A)
    returns = np.asarray(returns, dtype=float)
    rebalance = np.ones(targets.shape[1], bool) if rebalance is None else np.asarray(rebalance)
    return b.simulate(targets, rebalance, returns, cost, tax)


def test_single_asset_compounds_returns_minus_initial_cost():
    out = run([[1.0, 0.0]] * 3, [[0.10, 0.0], [-0.05, 0.0]], cost=0.001)
    assert out.paths[0].tolist() == pytest.approx([1.0, 0.999 * 1.10, 0.999 * 1.10 * 0.95])
    assert out.costs[0] == pytest.approx(0.001)  # no turnover after the purchase


def test_regime_read_at_month_end_drives_the_next_month_only():
    out = run([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], [[0.10, 0.0], [0.10, 0.0]])
    assert out.paths[0].tolist() == pytest.approx([1.0, 1.1, 1.1])


def test_no_trade_between_rebalancing_dates_lets_weights_drift():
    out = run([[0.5, 0.5]] * 3, [[1.0, 0.0], [0.0, 0.0]], rebalance=[1, 0, 0], cost=0.01)
    assert out.costs[0] == pytest.approx(0.01)  # only the initial purchase
    assert out.paths[0, -1] == pytest.approx(0.99 * 1.5)


def test_rebalancing_pays_cost_on_turnover():
    out = run([[0.5, 0.5]] * 3, [[1.0, 0.0], [0.0, 0.0]], cost=0.01)
    v1 = 0.99 * 1.5
    assert out.paths[0, 1] == pytest.approx(v1)
    # Drifted (2/3, 1/3) -> (1/2, 1/2): 1/3 of the value is traded.
    assert out.paths[0, 2] == pytest.approx(v1 * (1 - 0.01 / 3))


def test_rebalancing_realises_taxed_gains_on_average_cost():
    out = run([[0.5, 0.5]] * 3, [[1.0, 0.0], [0.0, 0.0]], tax=0.3)
    assert out.paths[0, 1] == pytest.approx(1.5 - 0.3 * 0.5)  # liquidation value
    # Rebalancing sells 0.25 of A (cost basis 0.125): realised gain 0.125, tax 0.0375.
    assert out.taxes[0] == pytest.approx(0.0375)
    hold = 0.5 * (1.5 - 0.0375)
    unrealised = hold - 0.5 * hold / 1.0  # A's basis shrinks pro rata; B gained nothing
    assert out.paths[0, 2] == pytest.approx(2 * hold - 0.3 * unrealised)


def test_realised_losses_are_carried_forward():
    targets = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]
    returns = [[-0.5, 0.0], [0.0, 1.0], [0.0, 0.0]]  # A halves, sold; B doubles, sold
    out = run(targets, returns, tax=0.3)
    assert out.taxes[0] == 0.0  # the gain on B is fully offset by the loss on A
    assert out.paths[0, -1] == pytest.approx(1.0)


def test_accumulating_etfs_pay_no_tax_until_a_sale():
    # Buy and hold: nothing is taxed along the way, only the liquidation value bears the tax.
    out = run([[1.0]] * 3, [[0.10], [0.10]], rebalance=[1, 0, 0], tax=0.3)
    assert out.taxes[0] == 0.0
    assert out.paths[0, -1] == pytest.approx(1.21 - 0.3 * 0.21)


def test_path_metrics_known_values():
    dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-31", "2020-07-31", "2021-01-31"]))
    m = b.path_metrics(np.array([[1.0, 0.8, 1.21]]), dates, np.zeros(2)).iloc[0]
    years = (dates[-1] - dates[0]).days / 365.25
    assert m["cagr_pct"] == pytest.approx((1.21 ** (1 / years) - 1) * 100)
    assert m["max_drawdown_pct"] == pytest.approx(-20.0)
    assert m["calmar"] == pytest.approx(m["cagr_pct"] / 20.0)
    assert m["total_return_pct"] == pytest.approx(21.0)


# ---------------------------------------------------------------------------
# Monthly alignment
# ---------------------------------------------------------------------------


def test_align_inputs_starts_when_everything_is_known_and_keeps_partial_month():
    days = pd.bdate_range("2024-01-01", "2024-05-15")
    n = len(days)
    cols = [*CFG.asset_keys, b.BENCHMARK_COL]
    total = pd.DataFrame({k: np.linspace(100, 120, n) for k in cols}, index=days)
    total.loc[:"2024-02-10", "NDX2X"] = np.nan  # QLD listed later
    ratios = pd.DataFrame({X_COL: [np.nan] * 10 + [5.0] * (n - 10), Y_COL: -3.0}, index=days)
    inputs = b.align_inputs(total, ratios, {"Equities": "SPY"})
    assert inputs.closes.index[0] == pd.Timestamp("2024-02-29")  # first complete month-end
    assert inputs.closes.index[-1] == pd.Timestamp("2024-05-15")  # partial current month
    assert set(inputs.regimes["quadrant"]) == {Quadrant.DISINFLATIONARY_BOOM}
    assert inputs.daily_regime["quadrant"] == Quadrant.DISINFLATIONARY_BOOM


def test_monthly_returns_from_total_return_closes():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    closes = pd.DataFrame({"CASH": [100.0, 101.0, 102.01]}, index=dates)
    inputs = b.BrownInputs(closes, pd.DataFrame(), pd.Series(dtype=object), {})
    assert b.monthly_returns(inputs, ["CASH"]).ravel() == pytest.approx([0.01, 0.01])


# ---------------------------------------------------------------------------
# End-to-end ranking on synthetic markets
# ---------------------------------------------------------------------------

SIGNS = {
    Quadrant.DISINFLATIONARY_BOOM: (1.0, -1.0),
    Quadrant.INFLATIONARY_BOOM: (1.0, 1.0),
    Quadrant.INFLATIONARY_BUST: (-1.0, 1.0),
    Quadrant.DEFLATIONARY_BUST: (-1.0, -1.0),
}


def synthetic_inputs(
    quadrants: list[Quadrant],
    asset_returns: dict[str, list[float]],
    xy: tuple[float, float] = (-10.0, 10.0),
    keys: list[str] | None = None,
    bench: str = "SPX",
) -> b.BrownInputs:
    dates = pd.date_range("2015-01-31", periods=len(quadrants), freq="ME")
    closes = pd.DataFrame(index=dates)
    for key in keys or CFG.asset_keys:
        r = asset_returns.get(key, [0.0] * (len(dates) - 1))
        closes[key] = 100 * np.cumprod([1.0, *(1 + np.array(r))])
    closes[b.BENCHMARK_COL] = closes[bench]
    regimes = pd.DataFrame(
        {
            X_COL: [15.0 * SIGNS[q][0] for q in quadrants],
            Y_COL: [15.0 * SIGNS[q][1] for q in quadrants],
            "quadrant": quadrants,
        },
        index=dates,
    )
    daily = pd.Series(
        {"date": dates[-1], X_COL: xy[0], Y_COL: xy[1], "quadrant": Quadrant.INFLATIONARY_BUST}
    )
    return b.BrownInputs(closes, regimes, daily, {})


@pytest.fixture(scope="module")
def market() -> b.BrownInputs:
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
    return synthetic_inputs(quadrants, returns)


def test_run_brown_ranks_by_calmar_and_recommends_for_todays_quadrant(market):
    res = b.run_brown(CFG, market)
    assert res.unobserved == [Quadrant.INFLATIONARY_BOOM, Quadrant.DEFLATIONARY_BUST]
    # D-Boom share x I-Bust share x I-Bust mix x gold rules x rebalancing rules
    fixed = 4 * 4 * 3 * N_GOLD * N_RULES
    dynamic = 2 * 2 * 3 * 3 * N_GOLD * N_RULES  # min x max x scale x I-Bust mix x ...
    assert len(res.specs) == fixed + dynamic
    top = res.metrics.iloc[0]
    assert top["id"] == res.winner and top["rank"] == 1
    assert (res.metrics["calmar"].diff().dropna() <= 1e-12).all()  # sorted by Calmar
    assert res.equity().iloc[0] == CFG.initial_capital
    assert (res.metrics[["costs", "taxes"]] >= 0).all().all()
    reco = res.recommendation().set_index("ticker")["weight_pct"]
    assert reco.sum() == pytest.approx(100.0)
    assert reco["IEF"] == 0.0 and reco["QLD"] == 0.0  # avoided in an inflationary bust
    hist = res.allocation_history()
    assert hist.iloc[0][CFG.labels["NDX2X"]] > 0
    assert hist.iloc[-1][CFG.labels["NDX2X"]] == 0.0
    best = res.best_by_rule()
    assert len(best) == 2 * N_RULES and best["rank"].iloc[0] == 1
    assert b.regime_counts(res.inputs.regimes).to_dict() == {
        "Disinflationary Boom": 15,
        "Inflationary Boom": 0,
        "Inflationary Bust": 15,
        "Deflationary Bust": 0,
    }


def test_frictionless_references_match_raw_prices(market):
    res = b.run_brown(FRICTIONLESS, market)
    spx = market.closes["SPX"]
    assert res.benchmark.iloc[-1] == pytest.approx(CFG.initial_capital * spx.iloc[-1] / spx.iloc[0])
    taxed = b.run_brown(CFG, market)
    assert taxed.benchmark.iloc[-1] < res.benchmark.iloc[-1]  # cost and liquidation tax bite


def test_dynamic_winner_uses_todays_coordinates(market):
    spec = b.StrategySpec(
        (1.0, 0.5, 0.3, 1.0), weighting=b.Weighting.DYNAMIC, share_range=(0.3, 0.85), scale_pct=20
    )
    res = b.run_brown(CFG, market, [spec])
    expected = 0.3 + 0.55 * np.tanh(0.5) ** 2  # today's X = -10, Y = 10
    assert res.today_share() == pytest.approx(expected)
    reco = res.recommendation().set_index("ticker")["weight_pct"]
    assert reco["IXC"] == pytest.approx(expected * 30)  # energy = 30% of the priority sleeve
    assert reco["GLD"] == pytest.approx((1 - expected) * 100)  # remainder sleeve = gold
    table = res.weights_table()
    assert len(table) == 8 and table.index[0].endswith("near the axes")


def test_run_brown_needs_a_year_of_data():
    with pytest.raises(ValueError, match="13 month-ends"):
        b.run_brown(CFG, synthetic_inputs([Quadrant.INFLATIONARY_BOOM] * 6, {}))


# ---------------------------------------------------------------------------
# Inflation curve (display only)
# ---------------------------------------------------------------------------


def test_align_cpi_maps_months_and_leaves_unpublished_months_empty():
    cpi = pd.Series(
        [100.0, 101.0, 102.0], index=pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])
    )
    dates = pd.DatetimeIndex(
        pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-15"])
    )
    aligned = b.align_cpi(cpi, dates)
    assert aligned.index.equals(dates)
    assert aligned.iloc[:3].tolist() == [100.0, 101.0, 102.0]
    assert np.isnan(aligned.iloc[-1])  # April CPI not published yet


def test_inflation_curve_starts_at_capital(market):
    cpi = pd.Series(np.linspace(100, 110, len(market.closes)), index=market.closes.index)
    cpi.iloc[-1] = np.nan
    res = b.run_brown(CFG, dataclasses.replace(market, cpi=cpi))
    curve = res.inflation()
    assert curve.iloc[0] == CFG.initial_capital
    assert curve.iloc[-1] == pytest.approx(CFG.initial_capital * cpi.iloc[-2] / 100)
    assert len(curve) == len(cpi) - 1
    assert b.run_brown(CFG, market).inflation() is None  # no CPI data: no curve


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([59.5, 25.5, 10.5, 4.5, 0.0], [60, 26, 10, 4, 0]),
        ([4.5, 10.500000000001, 59.499999999999, 25.5], [4, 10, 60, 26]),  # float noise, any order
        ([40.0, 36.0, 24.0], [40, 36, 24]),
        ([33.4, 33.3, 33.3], [34, 33, 33]),
    ],
)
def test_round_percentages_keeps_the_total(values, expected):
    rounded = b.round_percentages(values)
    assert rounded.tolist() == expected and rounded.sum() == 100


def test_cagr_objective_picks_the_highest_return(market):
    calmar = b.run_brown(CFG, market)
    cagr = b.run_brown(CFG, market, objective=b.Objective.CAGR)
    assert cagr.objective is b.Objective.CAGR
    assert (cagr.metrics["cagr_pct"].diff().dropna() <= 1e-12).all()  # sorted by CAGR
    assert cagr.metrics.iloc[0]["cagr_pct"] == cagr.metrics["cagr_pct"].max()
    assert (
        cagr.reference_metrics.loc["Enhanced Brown (winner)", "cagr_pct"]
        >= (calmar.reference_metrics.loc["Enhanced Brown (winner)", "cagr_pct"])
    )
    assert calmar.objective is b.Objective.CALMAR  # default


def test_inflationary_boom_nasdaq_x2_is_capped_at_10pct_of_the_portfolio():
    tpl = CFG.quadrants[Quadrant.INFLATIONARY_BOOM]
    assert tpl.split == ("SPX", "NDX2X")
    assert max(tpl.split_options) <= 0.10 and tpl.split_options == (0, 0.05, 0.1)
    qi = list(b.QUADRANTS).index(Quadrant.INFLATIONARY_BOOM)
    keys = CFG.asset_keys
    for amount in tpl.split_options:
        s = [0.0] * 4
        s[qi] = amount
        spec = b.StrategySpec((1.0, 0.3, 0.3, 1.0), priority=(0.6,) * 4, split=tuple(s))
        w = dict(zip(keys, spec.weights(CFG)[qi], strict=True))
        # 60% priority sleeve: 30% gold / 70% S&P 500, then `amount` moved SPY -> QLD.
        assert w["GOLD"] == pytest.approx(0.18)
        assert w["NDX2X"] == pytest.approx(amount)
        assert w["SPX"] == pytest.approx(0.42 - amount)
        assert sum(w.values()) == pytest.approx(1.0)
    assert "I-Boom QLD 10% (from SPY)" in spec.label(CFG)
    # The same weight applies month by month, other quadrants untouched.
    q_idx = np.array([qi, 0, qi])
    tw = spec.targets(CFG, q_idx, np.zeros(3), np.zeros(3))
    assert tw[[0, 2], keys.index("NDX2X")] == pytest.approx([0.10, 0.10])


def test_split_never_takes_more_than_the_asset_holds():
    qi = list(b.QUADRANTS).index(Quadrant.INFLATIONARY_BOOM)
    s = [0.0] * 4
    s[qi] = 0.10
    # 30% priority share, 70% of it gold: only 9% S&P 500 to move.
    spec = b.StrategySpec((1.0, 0.7, 0.3, 1.0), priority=(0.3,) * 4, split=tuple(s))
    w = dict(zip(CFG.asset_keys, spec.weights(CFG)[qi], strict=True))
    assert w["SPX"] == pytest.approx(0.0, abs=1e-12)
    assert w["NDX2X"] == pytest.approx(0.09)
    assert sum(w.values()) == pytest.approx(1.0)


def test_restrict_maps_unseen_quadrants_to_defaults_instead_of_dropping():
    spec = b.StrategySpec((1.0, 0.7, 0.3, 1.0), priority=(0.4,) * 4, split=(0.0, 0.1, 0.0, 0.0))
    (kept,) = b.restrict_to_observed([spec], CFG, observed={2})
    d_priority, d_mix = b.default_spec_values(CFG)
    assert kept.priority[1] == d_priority[1]
    assert kept.mix[1] == d_mix[1] and kept.split[1] == b.default_split_values(CFG)[1]
    assert kept.priority[2] == 0.4 and kept.mix[2] == 0.3  # observed quadrant untouched


def test_lines_below_the_floor_are_redistributed_pro_rata():
    assert CFG.min_weight == 0.05
    # I-Boom 85% priority (30% gold / 70% S&P 500), remainder 70% energy / 30% T-bills:
    # T-bills would be 4.5% -> sold, their weight spread over the other lines.
    spec = b.StrategySpec((1.0, 0.3, 0.3, 1.0), priority=(0.85,) * 4)
    w = dict(zip(CFG.asset_keys, spec.weights(CFG)[IBOOM], strict=True))
    assert w["CASH"] == 0.0
    base = {"GOLD": 0.255, "SPX": 0.595, "ENERGY": 0.105}
    for k, v in base.items():
        assert w[k] == pytest.approx(v + 0.045 * v / 0.955)
    assert sum(w.values()) == pytest.approx(1.0)


def test_floor_never_pushes_the_capped_nasdaq_x2_above_10pct():
    s = [0.0] * 4
    s[IBOOM] = 0.10
    spec = b.StrategySpec((1.0, 0.3, 0.3, 1.0), priority=(0.85,) * 4, split=tuple(s))
    w = dict(zip(CFG.asset_keys, spec.weights(CFG)[IBOOM], strict=True))
    assert w["NDX2X"] == pytest.approx(0.10)
    assert w["CASH"] == 0.0 and sum(w.values()) == pytest.approx(1.0)


def test_floor_applies_month_by_month_to_dynamic_weights():
    spec = b.StrategySpec(
        (1.0, 0.3, 0.3, 1.0), weighting=b.Weighting.DYNAMIC, share_range=(0.3, 0.85), scale_pct=10
    )
    q_idx = np.full(3, IBOOM)
    w = spec.targets(CFG, q_idx, np.array([0.1, 20.0, 60.0]), np.array([0.1, 20.0, 60.0]))
    held = w[w > 0]
    assert (held >= 0.05 - 1e-12).all() and np.allclose(w.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# 5% rounding & zones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([0.255, 0.595, 0.105, 0.045], [0.25, 0.60, 0.10, 0.05]),
        ([0.3725, 0.2775, 0.35, 0.0], [0.35, 0.30, 0.35, 0.0]),
        ([0.425, 0.425, 0.15, 0.0], [0.45, 0.40, 0.15, 0.0]),  # tie: first listed wins
        ([0.10, 0.65, 0.25, 0.0], [0.10, 0.65, 0.25, 0.0]),  # already on the grid
    ],
)
def test_round_to_step_keeps_the_total_and_unheld_assets(weights, expected):
    rounded = b.round_to_step(np.array([weights]), 0.05)[0]
    assert rounded == pytest.approx(expected)
    assert rounded.sum() == pytest.approx(1.0)


def test_round_to_step_is_vectorised_and_optional():
    w = np.array([[0.62, 0.38, 0.0], [0.0, 0.07, 0.93]])
    assert b.round_to_step(w, 0.05) == pytest.approx(np.array([[0.6, 0.4, 0.0], [0.0, 0.05, 0.95]]))
    assert b.round_to_step(w, 0.0) is w


def test_shipped_targets_move_in_5pct_steps(market):
    spec = b.StrategySpec(
        (1.0, 0.5, 0.3, 1.0), weighting=b.Weighting.DYNAMIC, share_range=(0.3, 0.85), scale_pct=20
    )
    res = b.run_brown(US, market, [spec])
    reco = res.recommendation()["weight_pct"].to_numpy()
    assert reco == pytest.approx(np.round(reco / 5) * 5) and reco.sum() == pytest.approx(100)
    hist = res.allocation_history().to_numpy()
    assert np.allclose(hist / 0.05, np.round(hist / 0.05))


def test_zones_are_listed_default_first_and_unknown_zones_fail():
    assert ZONES[0] == RAW["default_zone"] == "United States"
    assert b.available_zones() == ZONES
    with pytest.raises(b.BrownConfigError, match="Unknown zone"):
        b.parse_brown_config(RAW, "Mars")


def test_global_zone_is_a_euro_portfolio_without_leverage():
    assert GLOBAL.region == "Global" and GLOBAL.currency == "EUR" and GLOBAL.symbol == "€"
    assert "NDX2X" not in GLOBAL.assets
    assert all(t.endswith(".DE") for t in GLOBAL.assets.values())  # UCITS, euro listings
    assert GLOBAL.benchmark == GLOBAL.assets["EQUITY"]
    assert GLOBAL.benchmark_name == "MSCI ACWI (buy & hold)"
    # The benchmark shares the equity sleeve's spliced history; cash is a plain ticker.
    assert GLOBAL.series_of(b.BENCHMARK_COL) == GLOBAL.series_of("EQUITY")
    assert GLOBAL.series_of("CASH") == "XEON.DE"
    assert GLOBAL.inflation_series and GLOBAL.inflation_series != US.inflation_series
    assert US.series_of("SPX") == "SPY" and US.benchmark_name == "S&P 500 (buy & hold)"


def test_build_asset_closes_follows_each_series_spec():
    days = pd.bdate_range("2024-01-01", periods=4)
    raw = pd.DataFrame(
        {"A": [10.0, 11.0, 12.1, 13.31], "FX": [1.0, 1.0, 1.1, 1.1], "C": 100.0}, index=days
    )
    cfg = dataclasses.replace(
        CFG,
        assets={"EQ": "A", "CASH": "C"},
        benchmark="A",
        series={"EQ": {"convert": "A", "fx": "FX"}},
    )
    closes = b.build_asset_closes(cfg, raw)
    assert list(closes.columns) == ["EQ", "CASH", b.BENCHMARK_COL]
    assert closes["EQ"].tolist() == pytest.approx([10.0, 11.0, 11.0, 12.1])  # in the zone ccy
    assert closes[b.BENCHMARK_COL].tolist() == pytest.approx(raw["A"].tolist())


def test_global_zone_runs_end_to_end_on_synthetic_prices():
    n = 30
    quadrants = [Quadrant.INFLATIONARY_BOOM] * 15 + [Quadrant.DEFLATIONARY_BUST] * 15
    rng = np.random.default_rng(7)
    returns = {k: list(rng.normal(0.004, 0.02, n - 1)) for k in GLOBAL.asset_keys}
    inputs = synthetic_inputs(quadrants, returns, keys=GLOBAL.asset_keys, bench="EQUITY")
    res = b.run_brown(GLOBAL, inputs)
    assert list(res.reference_metrics.index) == [
        "Enhanced Brown (winner)",
        "MSCI ACWI (buy & hold)",
        "Classic Brown 25x4",
    ]
    reco = res.recommendation().set_index("ticker")["weight_pct"]
    assert reco["DBZB.DE"] == 0.0  # avoided in an inflationary bust (today's quadrant)
    assert reco.sum() == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Gold rules: trend filter & cap (tested by the grid)
# ---------------------------------------------------------------------------


def test_trend_up_compares_with_the_moving_average_of_month_end_closes():
    closes = pd.Series([10.0, 11.0, 12.0, 9.0, 13.0])
    assert b.trend_up(closes, 3).tolist() == [True, True, True, False, True]  # 9 < 10.67


def iboom_weights(**gold) -> dict[str, float]:
    spec = b.StrategySpec((1.0, 0.7, 0.3, 1.0), priority=(0.85,) * 4, **gold)
    return dict(zip(CFG.asset_keys, spec.weights(CFG)[IBOOM], strict=True))


def test_gold_cap_moves_the_excess_to_the_other_held_assets_pro_rata():
    free = iboom_weights()  # 85% x 70% = 59.5% gold
    capped = iboom_weights(gold_cap=0.25)
    assert free["GOLD"] > 0.5 and capped["GOLD"] == pytest.approx(0.25)
    others = [k for k in CFG.asset_keys if k != "GOLD" and free[k] > 0]
    ratio = {k: capped[k] / free[k] for k in others}
    assert len(set(np.round(list(ratio.values()), 9))) == 1  # same growth for every line
    assert sum(capped.values()) == pytest.approx(1.0)
    assert capped["LONG_BONDS"] == 0.0  # never gold and bonds: bonds were not held


def test_trend_filter_sells_gold_only_while_its_trend_is_down():
    spec = b.StrategySpec((1.0, 0.7, 0.3, 1.0), priority=(0.85,) * 4, gold_filter=True)
    q_idx = np.full(2, IBOOM)
    w = spec.targets(CFG, q_idx, np.zeros(2), np.zeros(2), np.array([True, False]))
    gold = CFG.asset_keys.index("GOLD")
    assert w[0, gold] > 0.5 and w[1, gold] == 0.0
    assert np.allclose(w.sum(axis=1), 1.0)
    unfiltered = dataclasses.replace(spec, gold_filter=False)
    assert unfiltered.targets(CFG, q_idx, np.zeros(2), np.zeros(2), np.array([True, False]))[
        1, gold
    ] == pytest.approx(w[0, gold])


def test_gold_rules_keep_the_nasdaq_cap_and_the_floor():
    s = [0.0] * 4
    s[IBOOM] = 0.10
    spec = b.StrategySpec((1.0, 0.3, 0.3, 1.0), priority=(0.85,) * 4, split=tuple(s), gold_cap=0.25)
    w = dict(zip(CFG.asset_keys, spec.weights(US)[IBOOM], strict=True))  # rounded
    assert w["NDX2X"] == pytest.approx(0.10) and w["GOLD"] <= 0.25 + 1e-9
    assert all(v == 0 or v >= 0.05 - 1e-9 for v in w.values())
    assert sum(w.values()) == pytest.approx(1.0)


def test_gold_at_its_cap_receives_nothing_from_the_floor():
    # I-Bust: 30% priority (energy 30% / cash 70%) -> energy 9%, cash 21%, gold 70% capped
    # at 40%; a dropped line's weight must not push gold back above its cap.
    spec = b.StrategySpec((1.0, 0.5, 0.3, 1.0), priority=(0.3,) * 4, gold_cap=0.4)
    qi = Q.index(Quadrant.INFLATIONARY_BUST)
    w = dict(zip(CFG.asset_keys, spec.weights(CFG)[qi], strict=True))
    assert w["GOLD"] == pytest.approx(0.4) and sum(w.values()) == pytest.approx(1.0)


def test_gold_rule_labels_and_grid():
    spec = b.StrategySpec((1.0, 0.5, 0.5, 1.0), priority=(0.4,) * 4, gold_filter=True, gold_cap=0.4)
    assert spec.gold_label == "Trend filter · cap 40%"
    assert spec.label().endswith("· gold trend filter, gold ≤ 40% · every month")
    assert b.StrategySpec((1.0,) * 4, priority=(0.4,) * 4).gold_label == "No trend filter · no cap"
    assert set(US.gold.variants) == {(f, c) for f in (False, True) for c in (1.0, 0.4)}


def test_align_inputs_reads_the_gold_trend_on_its_whole_history():
    days = pd.bdate_range("2023-01-01", "2024-06-15")
    n = len(days)
    cols = [*CFG.asset_keys, b.BENCHMARK_COL]
    total = pd.DataFrame({k: np.linspace(100, 120, n) for k in cols}, index=days)
    total["GOLD"] = np.r_[np.linspace(100, 200, n - 60), np.linspace(200, 120, 60)]
    ratios = pd.DataFrame({X_COL: 5.0, Y_COL: 3.0}, index=days[days >= "2024-01-01"])
    inputs = b.align_inputs(total, ratios, {}, "GOLD", 10)
    trend = inputs.regimes[b.TREND_COL]
    assert inputs.closes.index[0] == pd.Timestamp("2024-01-31")
    assert trend.iloc[0]  # the 10-month mean uses 2023 closes, before the start
    assert not trend.iloc[-1]  # gold fell below its mean


def test_run_brown_reports_every_gold_rule(market):
    res = b.run_brown(CFG, market)
    best = res.best_by_gold_rule()
    assert len(best) == N_GOLD and best["rank"].iloc[0] == 1
    assert set(best["gold_rule"]) == {s.gold_label for s in res.specs}
    assert isinstance(res.gold_trend_up(), bool)


def test_shared_defaults_life_insurance_and_objective():
    # Defaults shared by the Enhanced Brown tab and the Portfolio Tracker (life insurance).
    for cfg in SHIPPED.values():
        assert (cfg.tax_rate, cfg.cost_rate, cfg.objective) == (0.0, 0.001, b.Objective.CALMAR)
    raw = copy.deepcopy(RAW)
    raw["objective"] = "cagr"
    assert b.parse_brown_config(raw, ZONES[0]).objective is b.Objective.CAGR
    raw.pop("objective")
    assert b.parse_brown_config(raw, ZONES[0]).objective is b.Objective.CALMAR
    raw["objective"] = "sharpe"
    with pytest.raises(b.BrownConfigError, match="objective"):
        b.parse_brown_config(raw, ZONES[0])


@pytest.mark.parametrize(
    ("day", "months", "expected"),
    [
        ("2026-12-31", b.CALENDAR_MONTHS[b.Rebalance.QUARTERLY], "2026-12-31"),  # today
        ("2027-01-01", b.CALENDAR_MONTHS[b.Rebalance.QUARTERLY], "2027-03-31"),
        ("2026-05-15", None, "2026-05-29"),  # 31 May 2026 is a Sunday: last business day
        ("2026-05-30", None, "2026-06-30"),  # after May's last business day: next month
        ("2027-01-10", b.CALENDAR_MONTHS[b.Rebalance.YEARLY], "2027-12-31"),
    ],
)
def test_month_end_on_or_after(day, months, expected):
    assert b.month_end_on_or_after(pd.Timestamp(day), months) == pd.Timestamp(expected)


def _winner(market, rule: b.Rebalance, daily_quadrant: Quadrant | None = None) -> b.BrownResult:
    inputs = market
    if daily_quadrant is not None:
        daily = market.daily_regime.copy()
        daily["quadrant"] = daily_quadrant
        inputs = dataclasses.replace(market, daily_regime=daily)
    return b.run_brown(
        CFG, inputs, [b.StrategySpec((1.0, 0.5, 0.3, 1.0), rule, priority=(0.7,) * 4)]
    )


def test_next_trade_of_calendar_rules(market):
    # The synthetic market's today is 30 June 2017, a quarter-end (Friday).
    quarterly = _winner(market, b.Rebalance.QUARTERLY).next_trade()
    assert quarterly.date == pd.Timestamp("2017-06-30") and quarterly.rule.label == quarterly.reason
    assert _winner(market, b.Rebalance.YEARLY).next_trade().date == pd.Timestamp("2017-12-29")


def test_next_trade_of_conditional_rules_waits_for_its_trigger(market):
    for rule in (b.Rebalance.ON_CHANGE, b.Rebalance.TARGET_MOVE_5):
        calm = _winner(market, rule).next_trade()  # same quadrant as the last month-end
        assert calm.date is None
        moved = _winner(market, rule, Quadrant.DISINFLATIONARY_BOOM).next_trade()
        assert moved.date == pd.Timestamp("2017-06-30")
    assert "0%" in _winner(market, b.Rebalance.TARGET_MOVE_5).next_trade().reason
    changed = _winner(market, b.Rebalance.ON_CHANGE, Quadrant.DISINFLATIONARY_BOOM).next_trade()
    assert "Inflationary Bust → Disinflationary Boom" in changed.reason

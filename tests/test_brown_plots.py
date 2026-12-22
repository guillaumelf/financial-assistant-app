"""Enhanced Brown Portfolio charts (synthetic result, no network)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.analytics import brown as b
from src.analytics.macro_quadrants import Quadrant
from src.charts import brown_plots as bp
from tests.test_brown import CFG, synthetic_inputs


@pytest.fixture(scope="module")
def result() -> b.BrownResult:
    n = 30
    quadrants = [Quadrant.DISINFLATIONARY_BOOM] * 12 + [Quadrant.INFLATIONARY_BUST] * 18
    rng = np.random.default_rng(1)
    returns = {k: list(rng.normal(0.005, 0.03, n - 1)) for k in CFG.asset_keys}
    return b.run_brown(CFG, synthetic_inputs(quadrants, returns))


def test_equity_drawdown_regime_panels(result):
    fig = bp.plot_equity_drawdown_regimes(result)
    names = [tr.name for tr in fig.data]
    # 3 value lines + 3 drawdown lines (no duplicate legend) + one strip per observed quadrant.
    assert names[:2] == ["Enhanced Brown (winner)", "Enhanced Brown (winner)"]
    assert sum(tr.showlegend is not False for tr in fig.data if tr.type == "scatter") == 3
    strips = [tr.name for tr in fig.data if tr.type == "bar"]
    assert strips == ["Disinflationary Boom", "Inflationary Bust"]
    assert fig.data[0].y[0] == pytest.approx(CFG.initial_capital)
    assert max(fig.data[1].y) <= 0.0  # drawdowns are never positive


def test_strategy_cloud_marks_references(result):
    fig = bp.plot_strategy_cloud(result)
    fixed, dynamic = fig.data[0], fig.data[1]
    assert fixed.marker.symbol == "circle" and dynamic.marker.symbol == "triangle-up"
    assert len(fixed.x) + len(dynamic.x) == len(result.specs)
    assert fixed.marker.cmin == dynamic.marker.cmin  # one shared Calmar colour scale
    assert fixed.marker.showscale and not dynamic.marker.showscale
    labels = [tr.name for tr in fig.data[2:]]
    assert labels == ["Enhanced Brown (winner)", "S&P 500 (buy & hold)", "Classic Brown 25x4"]
    winner = result.reference_metrics.loc["Enhanced Brown (winner)"]
    assert fig.data[2].y[0] == pytest.approx(winner["cagr_pct"])
    assert fig.data[2].y[0] == pytest.approx(result.metrics.iloc[0]["cagr_pct"])


def test_quadrant_weights_stack_to_100_and_flag_unobserved(result):
    fixed_only = [s for s in result.specs if s.weighting is b.Weighting.FIXED]
    result = b.run_brown(CFG, result.inputs, fixed_only)
    fig = bp.plot_quadrant_weights(result)
    assert [tr.name for tr in fig.data] == [CFG.labels[k] for k in CFG.asset_keys]
    totals = np.sum([np.array(tr.x) for tr in fig.data], axis=0)
    assert np.allclose(totals, 100.0)
    rows = list(fig.data[0].y)
    assert rows[1] == "Inflationary Boom*"
    assert "never observed" in fig.layout.title.text
    assert rows[0] == "Disinflationary Boom"
    colors = {tr.name: tr.marker.color for tr in fig.data}
    assert colors[CFG.labels["GOLD"]] == bp.ASSET_COLORS["GOLD"]


def test_recommendation_bars_only_held_assets(result):
    reco = result.recommendation()
    keys_by_label = {label: key for key, label in CFG.labels.items()}
    fig = bp.plot_recommendation(reco, keys_by_label)
    held = reco[reco["weight_pct"] > 0]
    assert sorted(fig.data[0].y) == sorted(held["asset"])
    assert "QLD" not in " ".join(fig.data[0].y)  # inflationary bust: Nasdaq x2 avoided
    empty = bp.plot_recommendation(reco.assign(weight_pct=0.0), keys_by_label)
    assert "No allocation" in empty.layout.annotations[0].text


def test_dynamic_winner_weights_show_both_ends(result):
    spec = b.StrategySpec(
        (1.0, 0.5, 0.5, 1.0), weighting=b.Weighting.DYNAMIC, share_range=(0.3, 0.85), scale_pct=20
    )
    fig = bp.plot_quadrant_weights(b.run_brown(CFG, result.inputs, [spec]))
    rows = list(fig.data[0].y)
    assert len(rows) == 8
    assert rows[:2] == [
        "Disinflationary Boom — near the axes",
        "Disinflationary Boom — in the corner",
    ]
    assert rows[2] == "Inflationary Boom — near the axes*"
    ndx = dict(zip(rows, fig.data[0].x, strict=True))
    assert ndx[rows[0]] == pytest.approx(30.0) and ndx[rows[1]] == pytest.approx(85.0)


def test_equity_chart_draws_inflation_and_thick_lines(result):
    cpi = pd.Series(np.linspace(100, 105, len(result.dates)), index=result.dates)
    res = b.run_brown(CFG, dataclasses.replace(result.inputs, cpi=cpi))
    fig = bp.plot_equity_drawdown_regimes(res)
    infl = [tr for tr in fig.data if tr.name == "US inflation (CPI)"]
    assert len(infl) == 1 and infl[0].line.dash == "dash"
    assert infl[0].y[0] == pytest.approx(CFG.initial_capital)
    assert fig.data[0].line.width == bp.VALUE_WIDTH > 2
    assert fig.data[1].line.width == bp.DRAWDOWN_WIDTH
    no_cpi = bp.plot_equity_drawdown_regimes(result)
    assert not [tr for tr in no_cpi.data if tr.name == "US inflation (CPI)"]


def test_legends_sit_below_the_plots_not_under_the_title(result):
    for fig in (bp.plot_equity_drawdown_regimes(result), bp.plot_strategy_cloud(result)):
        assert fig.layout.legend.yanchor == "top" and fig.layout.legend.y < 0

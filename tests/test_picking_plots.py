"""Stock Picking Quality/Value charts (synthetic market)."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.analytics import stock_picking as sp
from src.charts import picking_plots as pp
from tests.test_stock_picking import CFG, dip_then_rebound, synthetic_market

POOL = {"AAA": "Alpha", "BBB": "Beta"}


@pytest.fixture
def result():
    cfg = dataclasses.replace(CFG, channel_days=200)
    close = dip_then_rebound()
    return sp.simulate(
        synthetic_market(close, dividend_day=295), cfg, close.index[0], close.index[-1]
    )


def test_value_drawdown_chart(result):
    fig = pp.plot_value_drawdown(result)
    names = [tr.name for tr in fig.data if tr.showlegend is not False]
    assert names == [
        "Total deposited",
        sp.PASSIVE_LABEL,
        "Quality below -1 std",
        "Quality below -2 std",
    ]
    assert len(fig.data) == 1 + 2 * 3  # deposits + value & drawdown per strategy
    assert fig.data[0].line.dash == "dash"
    assert fig.layout.legend.y < 0  # legend below the plot, never over the title


def test_composition_donut_colors_follow_the_ticker(result):
    colors = pp.holding_colors(result, list(POOL))
    assert colors["AAA"] == pp.HOLDING_SLOTS[0]
    assert colors[sp.CASH_LABEL] == pp.CASH_COLOR
    fig = pp.plot_composition(result, "lower_1std", colors, POOL)
    pie = fig.data[0]
    assert pie.hole == 0.5 and "AAA" in pie.labels
    assert list(pie.marker.colors) == [colors[k] for k in pie.labels]
    assert sum(pie.values) == pytest.approx(result.composition("lower_1std").sum())
    assert fig.layout.showlegend is False  # labels are printed on the slices


def test_tail_folds_into_other():
    tickers = [f"T{i}" for i in range(10)]
    comp = pd.Series({tk: 10.0 + i for i, tk in enumerate(tickers)})
    colors = {tk: pp.HOLDING_SLOTS[i] for i, tk in enumerate(tickers[: len(pp.HOLDING_SLOTS)])}
    colors[pp.OTHER_LABEL] = pp.OTHER_COLOR
    folded = pp.fold_composition(comp, colors)
    assert len(folded) == len(pp.HOLDING_SLOTS) + 1
    assert folded[pp.OTHER_LABEL] == pytest.approx(comp.iloc[len(pp.HOLDING_SLOTS) :].sum())
    assert folded.sum() == pytest.approx(comp.sum())

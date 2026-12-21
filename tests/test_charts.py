import numpy as np
import pandas as pd
import pytest

from src.analytics import macro_quadrants as mq
from src.analytics import opportunity as op
from src.charts import quadrant_plots, quality_plots, theme, timing_plots

YEARS = pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"])


def prices(n: int = 2600) -> pd.DataFrame:
    idx = pd.bdate_range("2016-01-01", periods=n)
    rng = np.random.default_rng(3)
    return pd.DataFrame({"Close": 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))}, index=idx)


def test_financial_health_bars_and_line():
    data = pd.DataFrame(
        {"Free Cash Flow": [5e9, 6e9, 7e9, 8e9], "Net Income": [4e9, 5e9, 6e9, 9e9]}, index=YEARS
    )
    fig = quality_plots.plot_financial_health(data, "Test", "USD")
    kinds = [trace.type for trace in fig.data]
    assert kinds == ["bar", "scatter"]
    assert list(fig.data[0].x) == ["FY2022", "FY2023", "FY2024", "FY2025"]
    assert fig.data[0].y[0] == pytest.approx(5.0)  # scaled to billions
    assert "B USD" in fig.layout.yaxis.title.text
    assert fig.data[0].marker.color == theme.FCF_TEAL


def test_financial_health_empty():
    fig = quality_plots.plot_financial_health(pd.DataFrame(), "Empty")
    assert len(fig.data) == 0 and "No cash-flow" in fig.layout.annotations[0].text


def test_roic_history_axis_range_and_labels():
    roic = pd.Series([12.0, 18.0, 55.0], index=YEARS[:3])
    fig = quality_plots.plot_roic_history(roic, "Test")
    assert list(fig.layout.yaxis.range) == [0.0, 65.0]  # max(40, 55 + 10)
    assert list(fig.data[0].text) == ["12.0%", "18.0%", "55.0%"]
    neg = quality_plots.plot_roic_history(pd.Series([-5.0, 10.0], index=YEARS[:2]), "Neg")
    assert neg.layout.yaxis.range[0] == pytest.approx(-15.0)


def test_roic_history_empty_message():
    fig = quality_plots.plot_roic_history(pd.Series(dtype=float), "Bank")
    assert "not meaningful" in fig.layout.annotations[0].text


def test_price_vs_net_income_dual_axis():
    ni = pd.Series([1e9, 2e9, -0.5e9], index=YEARS[:3])
    fig = quality_plots.plot_price_vs_net_income(prices(), ni, "Test", "EUR")
    assert fig.data[0].type == "scatter" and fig.data[1].type == "bar"
    assert fig.data[1].yaxis == "y2"
    assert fig.layout.yaxis2.overlaying == "y" and fig.layout.yaxis2.rangemode == "tozero"


def test_regression_grid_four_panels_with_own_legends():
    hist = prices()
    views = [op.channel_view(hist, p) for p in timing_plots.DEFAULT_PERIODS]
    fig = timing_plots.plot_regression_channels(views, "Test")
    legends = {trace.legend for trace in fig.data}
    assert legends == {"legend", "legend2", "legend3", "legend4"}
    trend_names = [tr.name for tr in fig.data if tr.name and tr.name.startswith("Trend:")]
    assert len(trend_names) == 4 and all("% / yr" in n for n in trend_names)
    assert sum(1 for tr in fig.data if tr.name == "MA200") == 4  # full-history MA200
    titles = [a.text for a in fig.layout.annotations]
    assert titles[0].startswith("Period: 5y")
    assert fig.layout.height == timing_plots.PANEL_HEIGHT * 2


@pytest.mark.parametrize(
    ("periods", "rows", "cols"), [(["1y"], 1, 1), (["10y", "2y", "3mo"], 2, 2)]
)
def test_regression_grid_adapts_to_period_count(periods, rows, cols):
    views = [op.channel_view(prices(), p) for p in periods]
    fig = timing_plots.plot_regression_channels(views, "Test")
    assert {tr.legend for tr in fig.data} == {
        "legend" if i == 0 else f"legend{i + 1}" for i in range(len(periods))
    }
    assert fig.layout.height == timing_plots.PANEL_HEIGHT * rows
    assert ("xaxis2" in fig.layout) is (cols == 2)
    assert [a.text.split(" ·")[0] for a in fig.layout.annotations] == [
        f"Period: {p}" for p in periods
    ]


def test_regression_grid_empty():
    fig = timing_plots.plot_regression_channels([], "None")
    assert len(fig.data) == 0


def _trail() -> pd.DataFrame:
    idx = pd.date_range("2025-01-31", periods=6, freq="ME")
    x = [-5.0, -3.0, 1.0, 4.0, 6.0, 8.0]
    y = [2.0, 3.0, 1.0, -1.0, -3.0, -4.0]
    quadrants = [mq.classify_quadrant(a, b).value for a, b in zip(x, y, strict=True)]
    return pd.DataFrame({mq.X_COL: x, mq.Y_COL: y, "Quadrant": quadrants}, index=idx)


def test_quadrant_trajectory_structure():
    fig = quadrant_plots.plot_quadrant_trajectory(
        _trail(), "United States", {"Disinflationary Boom": ["Growth & Quality Equities"]}
    )
    assert len(fig.layout.shapes) == 4  # one wash per quadrant
    arrows = [a for a in fig.layout.annotations if a.showarrow]
    assert len(arrows) == 5  # one per consecutive pair of monthly points
    names = [tr.name for tr in fig.data]
    assert names[0] == "Monthly position" and names[-1].startswith("Current")
    assert fig.layout.xaxis.range[1] == pytest.approx(8.0 * 1.3)
    assert fig.layout.yaxis.scaleanchor == "x"
    labels = " ".join(a.text for a in fig.layout.annotations if not a.showarrow)
    assert "DISINFLATIONARY BOOM" in labels and "Growth &amp; Quality" not in labels
    assert "Growth & Quality Equities" in labels


def test_quadrant_trajectory_empty():
    fig = quadrant_plots.plot_quadrant_trajectory(pd.DataFrame(), "Eurozone")
    assert len(fig.data) == 0


def test_ratio_trends_two_panels():
    idx = pd.bdate_range("2015-01-01", periods=300)
    closes = pd.DataFrame(
        {"Equities": np.linspace(100, 200, 300), "Oil": 50.0, "Gold": 20.0, "Bonds": 10.0},
        index=idx,
    )
    ratios = mq.compute_ratios(closes, window=50)
    fig = quadrant_plots.plot_ratio_trends(ratios, "Global")
    assert len(fig.data) == 4
    assert {tr.legend for tr in fig.data} == {"legend", "legend2"}

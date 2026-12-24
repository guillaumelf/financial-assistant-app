"""Enhanced Brown Portfolio charts: equity/drawdown/regime, strategy cloud, weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import brown as b
from src.analytics.macro_quadrants import Quadrant
from src.charts import theme as t

# Fixed colour per asset (same everywhere in the tab), in config order.
ASSET_COLORS = {
    "NDX2X": "#6f42c1",  # purple: leveraged growth
    "SPX": "#1f77b4",  # blue: broad equities
    "EQUITY": "#1f77b4",  # blue: broad equities (world)
    "GOLD": "#d4a017",  # gold
    "LONG_BONDS": "#0e8a8a",  # teal: duration
    "ENERGY": "#e67e22",  # orange: energy
    "CASH": "#8c959f",  # gray: T-bills
}
# Reference roles: the winner, the zone's equity benchmark, the classic Brown.
WINNER_COLOR = "#2e7d32"
BENCHMARK_COLOR = t.TREND_BLUE
CLASSIC_COLOR = "#b58900"
# Thicker than the app default: three overlapping paths must stay readable.
VALUE_WIDTH = 3.5
DRAWDOWN_WIDTH = 2.5
INFLATION_COLOR = "#59636e"  # neutral ink (theme TEXT_SECONDARY), dashed
# Quadrant strip: the notebook's quadrant hues (Macro Quadrants tab washes), opaque enough to read.
QUADRANT_COLORS = {
    Quadrant.DISINFLATIONARY_BOOM: "rgba(128, 0, 128, 0.55)",
    Quadrant.INFLATIONARY_BOOM: "rgba(46, 160, 67, 0.60)",
    Quadrant.INFLATIONARY_BUST: "rgba(255, 140, 0, 0.65)",
    Quadrant.DEFLATIONARY_BUST: "rgba(31, 119, 180, 0.60)",
}


def _legend_below(fig: go.Figure, y: float, bottom: int) -> None:
    """Horizontal legend under the plot: above it, it wraps into the title (and the subplot
    titles) on narrow screens."""
    fig.update_layout(
        margin={"t": 60, "b": bottom},
        legend={"orientation": "h", "yanchor": "top", "y": y, "x": 0.0, "xanchor": "left"},
    )


def plot_equity_drawdown_regimes(result: b.BrownResult) -> go.Figure:
    """Value of the initial capital (winner vs benchmark vs classic Brown, with the zone's
    inflation as the purchasing-power yardstick), drawdowns, quadrant strip."""
    cfg = result.cfg
    sym = cfg.symbol
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.25, 0.15],
        vertical_spacing=0.04,
        subplot_titles=(
            f"Value if liquidated ({sym}): after trading costs and French flat tax",
            "Drawdown (%)",
            "Macro quadrant (month-end)",
        ),
    )
    series = {
        b.WINNER_NAME: (result.equity(), WINNER_COLOR),
        cfg.benchmark_label: (result.benchmark, BENCHMARK_COLOR),
        b.CLASSIC_NAME: (result.classic, CLASSIC_COLOR),
    }
    for name, (values, color) in series.items():
        fig.add_scatter(
            x=values.index,
            y=values,
            name=name,
            legendgroup=name,
            line={"color": color, "width": VALUE_WIDTH},
            hovertemplate=f"{name}: {sym}%{{y:,.0f}}<extra></extra>",
            row=1,
            col=1,
        )
        dd = (values / values.cummax() - 1.0) * 100
        fig.add_scatter(
            x=dd.index,
            y=dd,
            name=name,
            legendgroup=name,
            showlegend=False,
            line={"color": color, "width": DRAWDOWN_WIDTH},
            hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
            row=2,
            col=1,
        )
    inflation = result.inflation()
    if inflation is not None:
        # Purchasing-power yardstick: dashed neutral ink, distinct from the three portfolios.
        fig.add_scatter(
            x=inflation.index,
            y=inflation,
            name=cfg.inflation_label,
            line={"color": INFLATION_COLOR, "width": VALUE_WIDTH - 1, "dash": "dash"},
            hovertemplate=f"Inflation: {sym}%{{y:,.0f}}<extra></extra>",
            row=1,
            col=1,
        )
    regimes = result.inputs.regimes["quadrant"].map(Quadrant)
    for quadrant in b.QUADRANTS:
        mask = (regimes == quadrant).to_numpy()
        if not mask.any():
            continue
        fig.add_bar(
            x=regimes.index[mask],
            y=np.ones(mask.sum()),
            name=quadrant.value,
            marker={"color": QUADRANT_COLORS[quadrant], "line": {"width": 0}},
            hovertemplate=f"{quadrant.value}<extra></extra>",
            row=3,
            col=1,
        )
    t.base_layout(fig, f"Enhanced Brown Portfolio vs {cfg.benchmark_label}", height=780)
    fig.update_layout(bargap=0, barmode="overlay")
    _legend_below(fig, y=-0.05, bottom=90)
    fig.update_yaxes(tickprefix=sym, tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(visible=False, showgrid=False, range=[0, 1], row=3, col=1)
    for annotation in fig.layout.annotations:
        annotation.font = {"size": 12, "color": t.TEXT_SECONDARY}
        annotation.x, annotation.xanchor = 0.0, "left"
    return fig


def plot_strategy_cloud(result: b.BrownResult) -> go.Figure:
    """Every simulated strategy: CAGR vs max drawdown, coloured by Calmar; references labelled."""
    m = result.metrics
    cmin, cmax = float(m["calmar"].min()), float(m["calmar"].max())
    fig = go.Figure()
    # One trace per weighting type (marker shape), one shared Calmar colour scale.
    for i, (weighting, symbol) in enumerate(
        [(b.Weighting.FIXED, "circle"), (b.Weighting.DYNAMIC, "triangle-up")]
    ):
        part = m[m["weighting"] == weighting.label]
        if part.empty:
            continue
        add = fig.add_scattergl  # WebGL: tens of thousands of points stay fluid
        add(
            x=part["max_drawdown_pct"],
            y=part["cagr_pct"],
            mode="markers",
            name=f"{weighting.label} ({len(part):,})",
            marker={
                "size": 8,
                "symbol": symbol,
                "color": part["calmar"],
                "colorscale": "Greens",
                "cmin": cmin,
                "cmax": cmax,
                "showscale": i == 0,
                "colorbar": {"title": {"text": "Calmar"}, "thickness": 12},
                "line": {"color": t.SURFACE, "width": 1},
            },
            customdata=np.column_stack([part["rank"], part["strategy"], part["calmar"]]),
            hovertemplate=(
                "#%{customdata[0]} · %{customdata[1]}<br>CAGR %{y:.1f}% · Max DD %{x:.1f}%"
                "<br>Calmar %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    refs = result.reference_metrics
    markers = {
        b.WINNER_NAME: ("star", 20, WINNER_COLOR),
        result.cfg.benchmark_name: ("diamond", 15, BENCHMARK_COLOR),
        b.CLASSIC_NAME: ("square", 13, CLASSIC_COLOR),
    }
    for name, (symbol, size, color) in markers.items():
        row = refs.loc[name]
        fig.add_scatter(
            x=[row["max_drawdown_pct"]],
            y=[row["cagr_pct"]],
            mode="markers+text",
            name=name,
            text=[name.split(" (")[0]],
            textposition="top center",
            textfont={"color": t.TEXT_PRIMARY, "size": 12},
            marker={
                "symbol": symbol,
                "size": size,
                "color": color,
                "line": {"color": t.TEXT_PRIMARY, "width": 1},
            },
            hovertemplate=f"{name}<br>CAGR %{{y:.1f}}% · Max DD %{{x:.1f}}%<extra></extra>",
        )
    t.base_layout(fig, "All simulated strategies: return vs worst drawdown", height=560)
    fig.update_layout(hovermode="closest")
    _legend_below(fig, y=-0.2, bottom=110)
    fig.update_xaxes(
        title_text="Max drawdown (%) — closer to 0 is better",
        ticksuffix="%",
        showgrid=True,
        gridcolor=t.GRID,
    )
    fig.update_yaxes(title_text="CAGR (%)", ticksuffix="%")
    return fig


def plot_quadrant_weights(result: b.BrownResult) -> go.Figure:
    """Winner's target weights per quadrant (100% stacked bars, fixed asset colours)."""
    cfg = result.cfg
    table = result.weights_table() * 100
    # Whole percentages, each row still summing to 100%.
    table[:] = np.vstack([b.round_percentages(row) for row in table.to_numpy()])
    unobserved = {q.value for q in result.unobserved}
    rows = [f"{name}*" if name.split(" — ")[0] in unobserved else name for name in table.index]
    fig = go.Figure()
    for key in cfg.asset_keys:
        values = table[key].to_numpy()
        fig.add_bar(
            y=rows,
            x=values,
            orientation="h",
            name=cfg.labels[key],
            marker={
                "color": ASSET_COLORS.get(key, t.TEXT_SECONDARY),
                "line": {"color": t.SURFACE, "width": 2},
            },
            text=[f"{v:.0f}%" if v >= 8 else "" for v in values],
            textposition="inside",
            insidetextfont={"color": t.SURFACE},
            hovertemplate=f"{cfg.labels[key]}: %{{x:.0f}}%<extra>%{{y}}</extra>",
        )
    title = "Winning strategy: target weights by quadrant"
    if unobserved:
        title += " (* never observed: default weights)"
    t.base_layout(fig, title, height=200 + 45 * len(rows))
    # Legend below the bars: above, it wraps into the title on narrow screens.
    fig.update_layout(
        barmode="stack",
        hovermode="closest",
        margin={"l": 290 if len(rows) > 4 else 170, "t": 50, "b": 80},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0.0, "traceorder": "normal"},
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=True, gridcolor=t.GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def plot_recommendation(reco: pd.DataFrame, keys_by_label: dict[str, str]) -> go.Figure:
    """Today's recommended weights (non-zero only), largest first."""
    reco = reco.assign(weight_pct=b.round_percentages(reco["weight_pct"]))  # sums to 100
    held = reco[reco["weight_pct"] > 0].sort_values("weight_pct")
    if held.empty:
        return t.empty_figure("No allocation")
    colors = [ASSET_COLORS.get(keys_by_label.get(a, ""), t.TEXT_SECONDARY) for a in held["asset"]]
    fig = go.Figure(
        go.Bar(
            y=held["asset"],
            x=held["weight_pct"],
            orientation="h",
            marker={"color": colors, "line": {"color": t.SURFACE, "width": 2}},
            text=[f"{v:.0f}%" for v in held["weight_pct"]],
            textposition="outside",
            textfont={"color": t.TEXT_PRIMARY},
            hovertemplate="%{y}: %{x:.0f}%<extra></extra>",
            showlegend=False,
        )
    )
    t.base_layout(fig, "", height=60 + 48 * len(held))
    fig.update_layout(margin={"l": 10, "r": 40, "t": 10, "b": 10}, hovermode="closest")
    fig.update_xaxes(visible=False, range=[0, float(held["weight_pct"].max()) * 1.25])
    fig.update_yaxes(showgrid=False)
    return fig

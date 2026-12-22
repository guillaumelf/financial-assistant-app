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
    "GOLD": "#d4a017",  # gold
    "LONG_BONDS": "#0e8a8a",  # teal: duration
    "ENERGY": "#e67e22",  # orange: energy
    "CASH": "#8c959f",  # gray: T-bills
}
SERIES_COLORS = {
    "Enhanced Brown (winner)": "#2e7d32",
    "S&P 500": t.TREND_BLUE,
    "Classic Brown 25x4": "#b58900",
}
# Quadrant strip: the notebook's quadrant hues (Tab 3 washes), opaque enough to read.
QUADRANT_COLORS = {
    Quadrant.DISINFLATIONARY_BOOM: "rgba(128, 0, 128, 0.55)",
    Quadrant.INFLATIONARY_BOOM: "rgba(46, 160, 67, 0.60)",
    Quadrant.INFLATIONARY_BUST: "rgba(255, 140, 0, 0.65)",
    Quadrant.DEFLATIONARY_BUST: "rgba(31, 119, 180, 0.60)",
}


def plot_equity_drawdown_regimes(result: b.BrownResult) -> go.Figure:
    """Value of $initial (winner vs S&P 500 vs classic Brown), drawdowns, quadrant strip and,
    when available, the real 10-year rate that drives the gold filter."""
    rates = result.inputs.rates
    titles = ["Portfolio value ($)", "Drawdown (%)", "Macro quadrant (month-end)"]
    heights = [0.6, 0.25, 0.15]
    if rates is not None:
        titles.append("Real 10y rate (%): 10y Treasury yield minus CPI inflation")
        heights = [0.5, 0.2, 0.1, 0.2]
    fig = make_subplots(
        rows=len(titles),
        cols=1,
        shared_xaxes=True,
        row_heights=heights,
        vertical_spacing=0.05,
        subplot_titles=titles,
    )
    series = {
        "Enhanced Brown (winner)": result.equity(),
        "S&P 500": result.benchmark,
        "Classic Brown 25x4": result.classic,
    }
    for name, values in series.items():
        color = SERIES_COLORS[name]
        fig.add_scatter(
            x=values.index,
            y=values,
            name=name,
            legendgroup=name,
            line={"color": color, "width": t.LINE_WIDTH},
            hovertemplate=f"{name}: $%{{y:,.0f}}<extra></extra>",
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
            line={"color": color, "width": 1.5},
            hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
            row=2,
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
    if rates is not None:
        fig.add_scatter(
            x=rates.index,
            y=rates[b.REAL_COL],
            name="Real 10y rate",
            showlegend=False,  # single series, named by the panel title
            line={"color": t.TEXT_PRIMARY, "width": 1.5},
            hovertemplate="Real 10y rate: %{y:.2f}%<extra></extra>",
            row=4,
            col=1,
        )
        fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinewidth=1.5, row=4, col=1)
    height = 720 if rates is None else 860
    t.base_layout(fig, "Enhanced Brown Portfolio vs S&P 500", height=height)
    fig.update_layout(bargap=0, barmode="overlay")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(visible=False, showgrid=False, range=[0, 1], row=3, col=1)
    for annotation in fig.layout.annotations:
        annotation.font = {"size": 12, "color": t.TEXT_SECONDARY}
        annotation.x, annotation.xanchor = 0.0, "left"
    return fig


def plot_strategy_cloud(result: b.BrownResult) -> go.Figure:
    """Every simulated strategy: CAGR vs max drawdown, coloured by Calmar; references labelled."""
    m = result.metrics
    fig = go.Figure()
    fig.add_scatter(
        x=m["max_drawdown_pct"],
        y=m["cagr_pct"],
        mode="markers",
        name=f"Simulated strategies ({len(m)})",
        marker={
            "size": 8,
            "color": m["calmar"],
            "colorscale": "Greens",
            "cmin": float(m["calmar"].min()),
            "cmax": float(m["calmar"].max()),
            "colorbar": {"title": {"text": "Calmar"}, "thickness": 12},
            "line": {"color": t.SURFACE, "width": 1},
        },
        customdata=np.column_stack([m["rank"], m["strategy"], m["calmar"]]),
        hovertemplate=(
            "#%{customdata[0]} · %{customdata[1]}<br>CAGR %{y:.1f}% · Max DD %{x:.1f}%"
            "<br>Calmar %{customdata[2]:.2f}<extra></extra>"
        ),
    )
    refs = result.reference_metrics
    markers = {
        "Enhanced Brown (winner)": ("star", 20, SERIES_COLORS["Enhanced Brown (winner)"]),
        "S&P 500 (buy & hold)": ("diamond", 15, SERIES_COLORS["S&P 500"]),
        "Classic Brown 25x4": ("square", 13, SERIES_COLORS["Classic Brown 25x4"]),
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
    t.base_layout(fig, "All simulated strategies: return vs worst drawdown", height=520)
    fig.update_layout(hovermode="closest")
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
    weights = result.winner_spec().weights(cfg) * 100
    unobserved = set(result.unobserved)
    rows = [f"{q.value}*" if q in unobserved else q.value for q in b.QUADRANTS]
    fig = go.Figure()
    for ai, key in enumerate(cfg.asset_keys):
        values = weights[:, ai]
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
            hovertemplate=f"{cfg.labels[key]}: %{{x:.1f}}%<extra>%{{y}}</extra>",
        )
    title = "Winning strategy: target weights by quadrant"
    if unobserved:
        title += " (* never observed: default weights)"
    t.base_layout(fig, title, height=380)
    # Legend below the bars: above, it wraps into the title on narrow screens.
    fig.update_layout(
        barmode="stack",
        hovermode="closest",
        margin={"l": 170, "t": 50, "b": 80},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0.0, "traceorder": "normal"},
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=True, gridcolor=t.GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def plot_recommendation(reco: pd.DataFrame, keys_by_label: dict[str, str]) -> go.Figure:
    """Today's recommended weights (non-zero only), largest first."""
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
            text=[f"{v:.1f}%" for v in held["weight_pct"]],
            textposition="outside",
            textfont={"color": t.TEXT_PRIMARY},
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            showlegend=False,
        )
    )
    t.base_layout(fig, "", height=60 + 48 * len(held))
    fig.update_layout(margin={"l": 10, "r": 40, "t": 10, "b": 10}, hovermode="closest")
    fig.update_xaxes(visible=False, range=[0, float(held["weight_pct"].max()) * 1.25])
    fig.update_yaxes(showgrid=False)
    return fig

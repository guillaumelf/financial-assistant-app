"""Gave-Darcet quadrant phase chart and ratio trend charts (``plot_quadrants_trajectory`` /
``plot_ratios`` in the notebook)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from src.analytics import macro_quadrants as mq
from src.charts import theme as t

# Quadrant placement: (x sign, y sign) -> quadrant name.
QUADRANT_POSITIONS = {
    (1, 1): mq.Quadrant.INFLATIONARY_BOOM,
    (-1, 1): mq.Quadrant.INFLATIONARY_BUST,
    (-1, -1): mq.Quadrant.DEFLATIONARY_BUST,
    (1, -1): mq.Quadrant.DISINFLATIONARY_BOOM,
}


def plot_quadrant_trajectory(
    trail: pd.DataFrame,
    region: str,
    favored_assets: dict[str, list[str]] | None = None,
) -> go.Figure:
    """Monthly (X, Y) trajectory on a centred 4-quadrant plane; latest point highlighted."""
    if trail.empty:
        return t.empty_figure(f"Not enough history to plot the {region} trajectory")
    x = trail[mq.X_COL].to_numpy(dtype=float)
    y = trail[mq.Y_COL].to_numpy(dtype=float)
    max_val = float(np.nanmax(np.abs(np.concatenate([x, y]))))
    margin = max(max_val * 1.3, 5.0)
    favored_assets = favored_assets or {}

    fig = go.Figure()
    # Quadrant washes + labels (neutral text, coloured background).
    for (sx, sy), quadrant in QUADRANT_POSITIONS.items():
        fig.add_shape(
            type="rect",
            x0=0,
            x1=sx * margin,
            y0=0,
            y1=sy * margin,
            line={"width": 0},
            fillcolor=t.QUADRANT_WASH[quadrant.value],
            layer="below",
        )
        assets = favored_assets.get(quadrant.value, [])
        subtitle = "<br>".join(f"• {a}" for a in assets[:3])
        fig.add_annotation(
            x=sx * margin * 0.5,
            y=sy * margin * 0.82,
            text=f"<b>{quadrant.value.upper()}</b>" + (f"<br>{subtitle}" if subtitle else ""),
            showarrow=False,
            font={"size": 11, "color": t.TEXT_SECONDARY},
            align="center",
        )

    # Trajectory: light -> dark blue towards the present (notebook's Blues gradient).
    n = len(trail)
    colors = sample_colorscale("Blues", list(np.linspace(0.3, 1.0, n)))
    for i in range(n - 1):
        fig.add_annotation(
            x=x[i + 1],
            y=y[i + 1],
            ax=x[i],
            ay=y[i],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor=colors[i],
            standoff=5,
            text="",
        )
    dates = [d.strftime("%b %Y") for d in trail.index]
    fig.add_scatter(
        x=x,
        y=y,
        mode="markers",
        name="Monthly position",
        marker={"size": t.MARKER_SIZE, "color": colors, "line": {"color": t.SURFACE, "width": 2}},
        customdata=np.column_stack([dates, trail["Quadrant"]]),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>Growth: %{x:+.1f}%<br>Inflation: %{y:+.1f}%"
            "<br>%{customdata[1]}<extra></extra>"
        ),
    )
    fig.add_scatter(
        x=[x[0]],
        y=[y[0]],
        mode="markers",
        name=f"Start ({dates[0]})",
        marker={
            "size": 13,
            "color": t.TRAIL_START_GRAY,
            "line": {"color": t.TEXT_PRIMARY, "width": 1},
        },
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=[x[-1]],
        y=[y[-1]],
        mode="markers+text",
        name=f"Current ({trail.index[-1]:%d %b %Y})",
        marker={
            "size": 18,
            "color": t.CURRENT_RED,
            "line": {"color": t.TEXT_PRIMARY, "width": 1.5},
        },
        text=["Now"],
        textposition="top right",
        textfont={"color": t.TEXT_PRIMARY, "size": 12},
        hoverinfo="skip",
    )

    t.base_layout(fig, f"Macro Trajectory (Gave-Darcet): {region}", height=620)
    axis_common = {
        "range": [-margin, margin],
        "zeroline": True,
        "zerolinewidth": 1.5,
        "zerolinecolor": t.TEXT_SECONDARY,
        "ticksuffix": "%",
        "showgrid": True,
        "gridcolor": t.GRID,
    }
    fig.update_xaxes(title_text="Growth axis: Equities / Oil vs 7y MA (%)", **axis_common)
    fig.update_yaxes(
        title_text="Inflation axis: Gold / Bonds vs 7y MA (%)",
        scaleanchor="x",
        scaleratio=1,
        **axis_common,
    )
    fig.update_layout(
        hovermode="closest",
        legend={"orientation": "h", "y": -0.12, "yanchor": "top", "x": 0, "xanchor": "left"},
        margin={"b": 80},
    )
    return fig


def plot_ratio_trends(ratios: pd.DataFrame, region: str, ma_years: int = 7) -> go.Figure:
    """Side-by-side ratio time series vs. their moving averages."""
    if ratios.empty:
        return t.empty_figure(f"No ratio data for {region}")
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.08,
        subplot_titles=(
            "Growth axis: Equities / Oil",
            "Inflation axis: Gold / Bonds",
        ),
    )
    specs = [
        (mq.GROWTH_RATIO, mq.GROWTH_MA, t.GROWTH_RATIO, t.GROWTH_MA, 1, "legend"),
        (mq.INFLATION_RATIO, mq.INFLATION_MA, t.INFLATION_RATIO, t.INFLATION_MA, 2, "legend2"),
    ]
    for ratio_col, ma_col, ratio_color, ma_color, col, legend in specs:
        fig.add_scatter(
            x=ratios.index,
            y=ratios[ratio_col],
            name=f"{ratio_col} ratio",
            mode="lines",
            line={"color": ratio_color, "width": 1.5},
            legend=legend,
            hovertemplate="%{y:.3f}<extra>Ratio</extra>",
            row=1,
            col=col,
        )
        fig.add_scatter(
            x=ratios.index,
            y=ratios[ma_col],
            name=f"{ma_years}-year moving average",
            mode="lines",
            line={"color": ma_color, "width": 2.5},
            legend=legend,
            hovertemplate="%{y:.3f}<extra>MA</extra>",
            row=1,
            col=col,
        )
    t.base_layout(fig, f"Market-Implied Ratios: {region}", height=420)
    for key, x_anchor in (("legend", 0.0), ("legend2", 0.54)):
        fig.update_layout(
            {
                key: {
                    "x": x_anchor + 0.005,
                    "y": 0.98,
                    "xanchor": "left",
                    "yanchor": "top",
                    "orientation": "v",
                    "bgcolor": "rgba(255,255,255,0.75)",
                    "font": {"size": 10, "color": t.TEXT_SECONDARY},
                }
            }
        )
    fig.update_yaxes(title_text="Ratio value", row=1, col=1)
    for annotation in fig.layout.annotations:
        annotation.font = {"size": 12, "color": t.TEXT_PRIMARY}
    return fig

"""Multi-period (2x2) linear regression channel grid, as in ``plot_regression_canal_multi``."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics.opportunity import ChannelView
from src.charts import theme as t

DEFAULT_PERIODS = ("5y", "3y", "1y", "6mo")
MAX_PANELS = 4
PANEL_HEIGHT = 380


def _band(
    fig: go.Figure,
    view: ChannelView,
    upper: str,
    lower: str,
    color: str,
    name: str,
    *,
    row: int,
    col: int,
    legend: str,
) -> None:
    x = view.frame.index
    fig.add_scatter(
        x=x,
        y=view.frame[upper],
        mode="lines",
        line={"width": 0},
        hoverinfo="skip",
        showlegend=False,
        legendgroup=name,
        legend=legend,
        row=row,
        col=col,
    )
    fig.add_scatter(
        x=x,
        y=view.frame[lower],
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor=color,
        name=name,
        legendgroup=name,
        legend=legend,
        hoverinfo="skip",
        row=row,
        col=col,
    )


def plot_regression_channels(views: list[ChannelView], name: str) -> go.Figure:
    """Grid of 1-4 panels (2 per row): Close, MA200, regression trend (CAGR in legend),
    +/-1 and +/-2 std bands.

    Each panel has its own legend (top-left of the panel) so the trend CAGR stays next to
    its chart, mirroring the notebook's per-axes legends.
    """
    views = views[:MAX_PANELS]
    if not views:
        return t.empty_figure(f"No price history for {name}")

    titles = [f"Period: {v.period} · Z-score {v.z_score:+.2f}" for v in views]
    cols = 1 if len(views) == 1 else 2
    rows = -(-len(views) // cols)  # ceil
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles,
        horizontal_spacing=0.07,
        vertical_spacing=0.14 if rows > 1 else 0.0,
    )
    for i, view in enumerate(views):
        row, col = divmod(i, cols)
        row, col = row + 1, col + 1
        legend = "legend" if i == 0 else f"legend{i + 1}"
        frame = view.frame
        _band(
            fig,
            view,
            "Upper 2 Std",
            "Lower 2 Std",
            t.BAND_2STD,
            "±2 Std Dev",
            row=row,
            col=col,
            legend=legend,
        )
        _band(
            fig,
            view,
            "Upper 1 Std",
            "Lower 1 Std",
            t.BAND_1STD,
            "±1 Std Dev",
            row=row,
            col=col,
            legend=legend,
        )
        fig.add_scatter(
            x=frame.index,
            y=frame["Close"],
            name="Close",
            mode="lines",
            line={"color": t.CLOSE_GRAY, "width": 1.5},
            legend=legend,
            hovertemplate="%{y:,.2f}<extra>Close</extra>",
            row=row,
            col=col,
        )
        if frame["MA200"].notna().any():
            fig.add_scatter(
                x=frame.index,
                y=frame["MA200"],
                name="MA200",
                mode="lines",
                line={"color": t.MA200_RED, "width": 1.5, "dash": "dash"},
                legend=legend,
                hovertemplate="%{y:,.2f}<extra>MA200</extra>",
                row=row,
                col=col,
            )
        fig.add_scatter(
            x=frame.index,
            y=frame["Trend"],
            name=f"Trend: {view.cagr_pct:+.1f}% / yr",
            mode="lines",
            line={"color": t.TREND_BLUE, "width": t.LINE_WIDTH},
            legend=legend,
            hovertemplate="%{y:,.2f}<extra>Trend</extra>",
            row=row,
            col=col,
        )

    height = PANEL_HEIGHT * rows
    t.base_layout(fig, f"Multi-Period Analysis (Channel & MA200): {name}", height=height)
    fig.update_layout(margin={"t": 90})
    # Place each panel's legend in its own top-left corner.
    for i in range(len(views)):
        axis_suffix = "" if i == 0 else str(i + 1)
        x_dom = fig.layout[f"xaxis{axis_suffix}"].domain
        y_dom = fig.layout[f"yaxis{axis_suffix}"].domain
        key = "legend" if i == 0 else f"legend{i + 1}"
        fig.update_layout(
            {
                key: {
                    "x": x_dom[0] + 0.005,
                    "y": y_dom[1] - 0.005,
                    "xanchor": "left",
                    "yanchor": "top",
                    "orientation": "v",
                    "bgcolor": "rgba(255,255,255,0.75)",
                    "font": {"size": 10, "color": t.TEXT_SECONDARY},
                }
            }
        )
    for annotation in fig.layout.annotations:  # subplot titles in neutral ink
        annotation.font = {"size": 12, "color": t.TEXT_PRIMARY}
    return fig

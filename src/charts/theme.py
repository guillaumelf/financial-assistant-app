"""Shared Plotly styling: notebook colour parity + recessive, readable chart anatomy.

Colours are taken from ``finance.ipynb`` (visual parity requirement). Layout follows a
quiet style: 1px solid recessive gridlines, 2px data lines, >= 8px markers, neutral text
inks (text never wears the series colour), unified hover.
"""

from __future__ import annotations

import plotly.graph_objects as go

# --- Notebook palette ----------------------------------------------------------
PRICE_ORANGE = "#f39c12"  # price line (Price vs Net Income, intrinsic-value plots)
EARNINGS_BLUE = "#2980b9"  # net income bars
FCF_TEAL = "#008080"  # free cash flow bars
NET_INCOME_RED = "#e74c3c"  # net income line (financial health)
ROIC_PURPLE = "#8e44ad"
CLOSE_GRAY = "rgba(0, 0, 0, 0.45)"  # notebook: black at alpha 0.3, darkened for legibility
MA200_RED = "#d62728"
TREND_BLUE = "#1f77b4"
BAND_1STD = "rgba(44, 160, 44, 0.10)"  # green, alpha 0.1
BAND_2STD = "rgba(44, 160, 44, 0.05)"  # green, alpha 0.05
GROWTH_RATIO = "rgba(31, 119, 180, 0.5)"  # #1f77b4 @ 0.5
GROWTH_MA = "#114a75"
INFLATION_RATIO = "rgba(212, 175, 55, 0.5)"  # #d4af37 @ 0.5
INFLATION_MA = "#aa840a"
TRAIL_START_GRAY = "#808080"
CURRENT_RED = "#e10600"

# Quadrant washes (notebook label colours at low opacity, text stays neutral).
QUADRANT_WASH = {
    "Inflationary Boom": "rgba(46, 160, 67, 0.08)",  # green, top-right
    "Inflationary Bust": "rgba(255, 140, 0, 0.09)",  # orange, top-left
    "Deflationary Bust": "rgba(31, 119, 180, 0.08)",  # blue, bottom-left
    "Disinflationary Boom": "rgba(128, 0, 128, 0.07)",  # purple, bottom-right
}

# --- Neutral inks & anatomy ------------------------------------------------------
TEXT_PRIMARY = "#1f2328"
TEXT_SECONDARY = "#59636e"
GRID = "#e6e8eb"
AXIS_ZERO = "#9aa1a9"
SURFACE = "#ffffff"
FONT_FAMILY = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"
LINE_WIDTH = 2
MARKER_SIZE = 9


def base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply the shared look to any figure (returns it for chaining)."""
    fig.update_layout(
        title={"text": title, "x": 0.0, "xanchor": "left", "font": {"size": 16}},
        template="plotly_white",
        height=height,
        font={"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
        hovermode="x unified",
        hoverlabel={"font": {"family": FONT_FAMILY, "size": 12}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": TEXT_SECONDARY},
        },
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=GRID,
        tickfont={"color": TEXT_SECONDARY},
        title_font={"color": TEXT_SECONDARY},
    )
    fig.update_yaxes(
        gridcolor=GRID,
        gridwidth=1,
        griddash="solid",
        zerolinecolor=AXIS_ZERO,
        tickfont={"color": TEXT_SECONDARY},
        title_font={"color": TEXT_SECONDARY},
    )
    return fig


def empty_figure(message: str, height: int = 300) -> go.Figure:
    """Placeholder figure with a centred message (no data available)."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"size": 14, "color": TEXT_SECONDARY},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_layout(fig, "", height)


def money_scale(max_abs: float) -> tuple[float, str]:
    """Pick a divisor and unit label (B / M / K) for statement amounts."""
    for divisor, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if max_abs >= divisor:
            return divisor, unit
    return 1.0, ""

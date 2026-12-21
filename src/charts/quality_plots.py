"""Quality drill-down charts: Financial Health, ROIC history, Price vs Net Income (10y)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.charts import theme as t

BAR_MAX_WIDTH_FRACTION = 0.45  # thin bars: leave air in each yearly slot


def _fiscal_year_labels(index: pd.Index) -> list[str]:
    return [f"FY{pd.Timestamp(d).year}" for d in index]


def plot_financial_health(data: pd.DataFrame, name: str, currency: str | None = None) -> go.Figure:
    """Annual Free Cash Flow (bars) vs. Net Income (line), as in ``plot_financial_health``.

    ``data``: chronological frame with ``Free Cash Flow`` and ``Net Income`` columns.
    """
    if data.empty:
        return t.empty_figure(f"No cash-flow / income data for {name}")
    max_abs = float(np.nanmax(np.abs(data.to_numpy(dtype=float))))
    divisor, unit = t.money_scale(max_abs)
    x = _fiscal_year_labels(data.index)
    ccy = f" {currency}" if currency else ""

    fig = go.Figure()
    if "Free Cash Flow" in data:
        fig.add_bar(
            x=x,
            y=data["Free Cash Flow"] / divisor,
            name="Free Cash Flow",
            marker={"color": t.FCF_TEAL, "cornerradius": 4},
            width=BAR_MAX_WIDTH_FRACTION,
            hovertemplate=f"%{{y:,.2f}}{unit}{ccy}<extra>Free Cash Flow</extra>",
        )
    if "Net Income" in data:
        fig.add_scatter(
            x=x,
            y=data["Net Income"] / divisor,
            name="Net Income",
            mode="lines+markers",
            line={"color": t.NET_INCOME_RED, "width": t.LINE_WIDTH},
            marker={"size": t.MARKER_SIZE, "line": {"color": t.SURFACE, "width": 2}},
            hovertemplate=f"%{{y:,.2f}}{unit}{ccy}<extra>Net Income</extra>",
        )
    t.base_layout(fig, f"Financial Health: {name}")
    fig.update_yaxes(title_text=f"Amount ({unit}{ccy})".replace("( ", "("), zeroline=True)
    return fig


def plot_roic_history(roic: pd.Series, name: str) -> go.Figure:
    """Chronological ROIC (%) curve with value labels (few yearly points)."""
    roic = roic.dropna()
    if roic.empty:
        return t.empty_figure(f"ROIC not meaningful for {name} (financials or invested capital)")
    x = [pd.Timestamp(d).year for d in roic.index]
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=roic.to_numpy(),
            mode="lines+markers+text",
            name="ROIC",
            line={"color": t.ROIC_PURPLE, "width": 3},
            marker={"size": 11, "line": {"color": t.SURFACE, "width": 2}},
            text=[f"{v:.1f}%" for v in roic.to_numpy()],
            textposition="top center",
            textfont={"color": t.TEXT_PRIMARY},
            hovertemplate="%{y:.1f}%<extra>ROIC</extra>",
            showlegend=False,
        )
    )
    t.base_layout(fig, f"Quality Check: ROIC of {name}", height=380)
    y_min, y_max = float(roic.min()), float(roic.max())
    fig.update_yaxes(
        title_text="ROIC (%)", range=[min(0.0, y_min - 10), max(40.0, y_max + 10)], ticksuffix="%"
    )
    fig.update_xaxes(tickmode="array", tickvals=x, ticktext=[str(v) for v in x])
    fig.update_layout(hovermode="closest")
    return fig


def plot_price_vs_net_income(
    prices: pd.DataFrame, net_income: pd.Series, name: str, currency: str | None = None
) -> go.Figure:
    """Price line vs. annual Net Income bars on a secondary axis (10y), as in
    ``plot_price_vs_value``. Dual axis is an explicit requirement of the spec."""
    if prices.empty:
        return t.empty_figure(f"No price history for {name}")
    ccy = currency or ""
    fig = go.Figure()
    fig.add_scatter(
        x=prices.index,
        y=prices["Close"],
        name="Price",
        mode="lines",
        line={"color": t.PRICE_ORANGE, "width": t.LINE_WIDTH},
        hovertemplate=f"%{{y:,.2f}} {ccy}<extra>Price</extra>",
    )
    ni = net_income.dropna()
    if not ni.empty:
        fig.add_bar(
            x=pd.to_datetime(ni.index),
            y=ni.to_numpy() / 1e9,
            name="Net Income (bn)",
            yaxis="y2",
            marker={"color": t.EARNINGS_BLUE, "opacity": 0.35, "cornerradius": 4},
            width=100 * 24 * 3600 * 1000,  # ~100 days, as in the notebook
            hovertemplate=f"%{{y:,.2f}} bn {ccy}<extra>Net Income</extra>",
        )
    t.base_layout(fig, f"Price / Profit Correlation: {name}", height=440)
    fig.update_layout(
        yaxis={"title": {"text": f"Share price ({ccy})".replace(" ()", "")}},
        yaxis2={
            "title": {"text": f"Net Income (bn {ccy})".replace(" )", ")")},
            "overlaying": "y",
            "side": "right",
            "rangemode": "tozero",
            "showgrid": False,
            "tickfont": {"color": t.TEXT_SECONDARY},
            "title_font": {"color": t.TEXT_SECONDARY},
        },
        barmode="overlay",
    )
    return fig

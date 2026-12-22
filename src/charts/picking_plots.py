"""Stock Picking Quality/Value charts: value & drawdown paths, portfolio composition donuts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import stock_picking as sp
from src.charts import theme as t

# Same look as the Enhanced Brown tab: S&P 500 in the notebook trend blue.
SERIES_COLORS = {
    sp.PASSIVE_KEY: t.TREND_BLUE,
    "lower_1std": "#2e7d32",
    "lower_2std": "#b58900",
}
FALLBACK_COLORS = ("#6f42c1", "#e67e22", "#0e8a8a")
VALUE_WIDTH = 3.5
DRAWDOWN_WIDTH = 2.5
INVESTED_COLOR = t.TEXT_SECONDARY  # neutral ink, dashed: deposits are not a strategy

# Composition: categorical slots in fixed order (validated default palette, light mode).
# Colour follows the ticker (pool order), never its rank; past the slots, "Other".
HOLDING_SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
OTHER_LABEL = "Other"
OTHER_COLOR = "#59636e"
CASH_COLOR = "#c9ced4"


def series_color(key: str, position: int) -> str:
    return SERIES_COLORS.get(key, FALLBACK_COLORS[position % len(FALLBACK_COLORS)])


def plot_value_drawdown(result: sp.PickingResult) -> go.Figure:
    """Liquidation value of each strategy with the cumulative deposits, and the drawdown of
    the time-weighted return (deposits removed, so only market moves show)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.06,
        subplot_titles=(
            "Value if liquidated ($): after IBKR fees and French flat tax",
            "Drawdown of the time-weighted return (%)",
        ),
    )
    invested = next(iter(result.strategies.values())).invested
    fig.add_scatter(
        x=invested.index,
        y=invested,
        name="Total deposited",
        line={"color": INVESTED_COLOR, "width": VALUE_WIDTH - 1.5, "dash": "dash"},
        hovertemplate="Deposited: $%{y:,.0f}<extra></extra>",
        row=1,
        col=1,
    )
    for pos, (key, res) in enumerate(result.strategies.items()):
        color = series_color(key, pos)
        fig.add_scatter(
            x=res.value.index,
            y=res.value,
            name=res.label,
            legendgroup=key,
            line={"color": color, "width": VALUE_WIDTH},
            hovertemplate=f"{res.label}: $%{{y:,.0f}}<extra></extra>",
            row=1,
            col=1,
        )
        dd = sp.drawdown(sp.time_weighted_index(res.value, res.invested)) * 100
        fig.add_scatter(
            x=dd.index,
            y=dd,
            name=res.label,
            legendgroup=key,
            showlegend=False,
            line={"color": color, "width": DRAWDOWN_WIDTH},
            hovertemplate=f"{res.label}: %{{y:.1f}}%<extra></extra>",
            row=2,
            col=1,
        )
    t.base_layout(
        fig,
        f"Monthly ${result.cfg.monthly_contribution:,.0f}: quality picking vs S&P 500 DCA",
        height=700,
    )
    fig.update_layout(
        margin={"t": 60, "b": 90},
        legend={"orientation": "h", "yanchor": "top", "y": -0.07, "x": 0.0, "xanchor": "left"},
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    return fig


def holding_colors(result: sp.PickingResult, pool_order: list[str]) -> dict[str, str]:
    """One colour per ticker shared by every donut: the tickers held by any active strategy
    take the categorical slots in pool order; the rest fold into "Other"."""
    held: set[str] = set()
    for s in result.cfg.strategies:
        comp = result.composition(s.key)
        held |= {k for k in comp.index if k != sp.CASH_LABEL}
    ranked = [tk for tk in pool_order if tk in held]
    # Keep the slots for the biggest positions overall when there are too many tickers.
    if len(ranked) > len(HOLDING_SLOTS):
        total = pd.Series(0.0, index=ranked)
        for s in result.cfg.strategies:
            comp = result.composition(s.key)
            total = total.add(comp.reindex(ranked).fillna(0.0) / comp.sum(), fill_value=0.0)
        keep = set(total.sort_values(ascending=False).index[: len(HOLDING_SLOTS)])
        ranked = [tk for tk in ranked if tk in keep]
    colors = {tk: HOLDING_SLOTS[i] for i, tk in enumerate(ranked)}
    colors[OTHER_LABEL] = OTHER_COLOR
    colors[sp.CASH_LABEL] = CASH_COLOR
    return colors


def fold_composition(comp: pd.Series, colors: dict[str, str]) -> pd.Series:
    """Tickers without a colour slot are summed into "Other" (cash stays apart)."""
    named = comp[[k in colors and k != OTHER_LABEL for k in comp.index]]
    rest = comp.drop(named.index).sum()
    out = named.copy()
    if rest > 0:
        out[OTHER_LABEL] = rest
    return out


def plot_composition(
    result: sp.PickingResult, key: str, colors: dict[str, str], names: dict[str, str]
) -> go.Figure:
    """Donut of the final portfolio (market value per holding, plus idle cash)."""
    res = result.strategies[key]
    comp = fold_composition(result.composition(key), colors)
    # Slices follow the palette's slot order (not their size): neighbours on the ring are
    # then the validated adjacent pairs, and the two grays (Other, Cash) close the loop.
    order = {k: i for i, k in enumerate(colors)}
    comp = comp.iloc[sorted(range(len(comp)), key=lambda i: order.get(comp.index[i], 99))]
    labels = list(comp.index)
    hover = [names.get(k, k) for k in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=comp.to_numpy(),
            customdata=hover,
            hole=0.5,
            sort=False,
            direction="clockwise",
            marker={
                "colors": [colors.get(k, OTHER_COLOR) for k in labels],
                "line": {"color": t.SURFACE, "width": 2},
            },
            textinfo="label+percent",
            texttemplate="%{label}<br>%{percent:.0%}",
            textposition="outside",
            textfont={"color": t.TEXT_PRIMARY},
            hovertemplate="%{customdata}: $%{value:,.0f} (%{percent:.1%})<extra></extra>",
        )
    )
    total = float(comp.sum())
    t.base_layout(fig, res.label, height=420)
    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        margin={"t": 60, "b": 30, "l": 30, "r": 30},
        annotations=[
            {
                "text": f"${total:,.0f}<br><span style='font-size:11px'>before tax</span>",
                "showarrow": False,
                "font": {"size": 15, "color": t.TEXT_PRIMARY},
            }
        ],
    )
    return fig

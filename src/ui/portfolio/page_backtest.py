"""Backtest fixed vs dynamic DCA on the sleeves' proxies, then wealth projections."""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import brown as b
from src.data.yf_client import download_closes
from src.portfolio import dca_backtest as bt
from src.portfolio.prices import eur_closes
from src.ui.portfolio.common import EURO, get_db
from src.ui.portfolio.data import load_snapshot

logger = logging.getLogger(__name__)

# Validated categorical slots 1-2 (dynamic = blue, fixed = orange); money invested in grey.
COLORS = {"dynamic": "#257de0", "fixed": "#f47230"}
INVESTED_COLOR = "#8a94a3"
BAND_FILL = "rgba(37, 125, 224, 0.16)"
LABELS = {"dynamic": "Dynamic DCA", "fixed": "Fixed DCA"}


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _brown_equity(zone: str) -> pd.Series:
    """The winner recommended by the Enhanced Brown tab's defaults (same config: tax, costs,
    criterion), in euros."""
    cfg = b.load_brown_config(zone)
    equity = b.run_brown(cfg, b.load_brown_inputs(cfg), objective=cfg.objective).equity()
    if cfg.currency != "EUR":  # e.g. the United States zone, in dollars
        fx = f"EUR{cfg.currency}=X"
        equity = bt.to_eur(equity, download_closes((fx,), "max")[fx])
    return equity


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _returns() -> pd.DataFrame:
    cfg = bt.load_backtest_config()
    zones = {p.brown_zone for p in cfg.proxies if p.brown_zone}
    brown = {z: _brown_equity(z) for z in zones}
    return bt.sleeve_returns(cfg, eur_closes(cfg.tickers, "max"), brown)


def _settings(rets: pd.DataFrame, first: pd.Timestamp) -> tuple[float, pd.Timestamp, float]:
    starts = [first] + [d for d in rets.index if d > first and d.month == 1]
    starts = [d for d in starts if len(rets[rets.index >= d]) >= 36]
    c1, c2, c3 = st.columns(3)
    monthly = c1.number_input(
        "Monthly DCA (€)", min_value=0.0, value=float(get_db().monthly_dca()), step=100.0,
        help="Same amount every month (default: the budget of the Parameters page).",
    )  # fmt: skip
    start = c2.selectbox(
        "Start", starts, format_func=lambda d: f"{d:%B %Y}", help="First month invested."
    )
    initial = c3.number_input("Initial capital (€)", min_value=0.0, value=0.0, step=1000.0)
    return monthly, start, initial


def _render_sleeves(cfg: bt.BacktestConfig, targets: dict[str, float]) -> None:
    total = sum(targets.values())
    sleeves = get_db().sleeves()
    left_out = sleeves[(sleeves["target"] > 0) & ~sleeves["name"].isin(list(targets))]
    rows = [
        {
            "sleeve": p.sleeve,
            "target": targets.get(p.sleeve, 0.0),
            "weight": targets.get(p.sleeve, 0.0) / total if total else 0.0,
            "proxy": p.label,
        }
        for p in cfg.proxies
    ]
    with st.expander("Sleeves, weights and proxies used", expanded=False):
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "sleeve": "Sleeve",
                "target": st.column_config.NumberColumn("Target", format="percent"),
                "weight": st.column_config.NumberColumn(
                    "Backtest weight", format="percent", help="Targets re-normalised to 100%"
                ),
                "proxy": "History used",
            },
        )
        if not left_out.empty:
            st.caption(
                f"Left out of the backtest: {', '.join(left_out['name'])} "
                "(targets of the other sleeves re-normalised)."
            )
        st.caption(
            "Before a sleeve's start date (Bitcoin, $MSTR) its weight is spread over the other "
            "sleeves. The Enhanced Brown history is the winner of the Brown engine (Global EUR "
            "zone, no tax: life-insurance contract) — chosen with hindsight, so it flatters "
            "that sleeve. The euro fund and the SCPI grow at a constant rate: their real ups "
            "and downs are not modelled."
        )


def _render_result(paths: dict[str, bt.DcaPath], table: pd.DataFrame) -> str:
    winner = str(table["value"].idxmax())
    cols = st.columns(2)
    for col, method in zip(cols, ("dynamic", "fixed"), strict=True):
        r = table.loc[method]
        col.markdown(f"**{LABELS[method]}**" + (" 🏆" if method == winner else ""))
        a, c, d = col.columns(3)
        a.metric("Value today", f"€ {r['value']:,.0f}", f"gain € {r['gain']:+,.0f}")
        c.metric("Annual return", f"{r['annual_return']:+.2%}", help="Money-weighted (XIRR)")
        d.metric("Max drawdown", f"{r['max_drawdown']:.1%}", help="Time-weighted")
    other = "fixed" if winner == "dynamic" else "dynamic"
    edge = table.loc[winner, "value"] - table.loc[other, "value"]
    st.caption(
        f"Same € {table.loc[winner, 'invested']:,.0f} invested with both methods; "
        f"the {winner} DCA ends € {edge:,.0f} higher "
        f"({table.loc[winner, 'annual_return'] - table.loc[other, 'annual_return']:+.2%} a "
        "year). No tax or fee: both buy the same total, so costs would be about equal."
    )

    fig = go.Figure()
    for method in ("dynamic", "fixed"):
        p = paths[method]
        fig.add_scatter(
            x=p.value.index, y=p.value.to_numpy(), name=LABELS[method], mode="lines",
            line={"color": COLORS[method], "width": 2},
            hovertemplate=f"{LABELS[method]}: € %{{y:,.0f}}<extra></extra>",
        )  # fmt: skip
    inv = paths["fixed"].invested
    fig.add_scatter(
        x=inv.index, y=inv.to_numpy(), name="Money invested", mode="lines",
        line={"color": INVESTED_COLOR, "width": 2, "dash": "dot", "shape": "hv"},
        hovertemplate="Invested: € %{y:,.0f}<extra></extra>",
    )  # fmt: skip
    fig.update_layout(
        height=400,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis={"title": "Value (€)", "tickprefix": "€ ", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")
    return winner


def _render_robustness(rets: pd.DataFrame, first: pd.Timestamp, targets, monthly) -> None:
    starts = [first] + [d for d in rets.index if d > first and d.month == 1]
    with st.spinner("Testing every start year…"):
        df = bt.compare_by_start(rets, targets, monthly, starts)
    if df.empty:
        return
    wins = int((df["edge"] > 0).sum())
    st.subheader("Does it depend on the start date?")
    st.caption(
        f"Both methods started each January (at least 3 years to today): the dynamic DCA "
        f"wins {wins} times out of {len(df)}, by {df['edge'].median():+.2%} a year (median)."
    )
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "start": st.column_config.DateColumn("Start", format="MMM YYYY"),
            "months": "Months",
            "fixed_value": st.column_config.NumberColumn("Fixed: value", format=EURO),
            "dynamic_value": st.column_config.NumberColumn("Dynamic: value", format=EURO),
            "fixed_return": st.column_config.NumberColumn("Fixed: annual", format="percent"),
            "dynamic_return": st.column_config.NumberColumn("Dynamic: annual", format="percent"),
            "edge": st.column_config.NumberColumn("Dynamic − fixed", format="percent"),
        },
    )


def _render_projection(path: bt.DcaPath, method: str, monthly: float, n_paths: int) -> None:
    st.subheader("Wealth projection")
    start_value = load_snapshot(get_db()).portfolio_value
    c1, c2, c3 = st.columns(3)
    years = c1.slider("Horizon (years)", 1, 40, 20)
    real = c2.toggle("In today's euros", value=True, help="Deflated by the inflation rate")
    inflation = c3.number_input(
        "Inflation (%/yr)", 0.0, 10.0, 2.0, 0.5, disabled=not real
    ) / 100  # fmt: skip
    proj = bt.project(
        path.twr.to_numpy(), start_value, monthly, years * 12, n_paths,
        inflation if real else 0.0,
    )  # fmt: skip
    dates = pd.date_range(pd.Timestamp.today().normalize(), periods=len(proj), freq="MS")
    fig = go.Figure()
    fig.add_scatter(
        x=dates, y=proj["p90"], mode="lines", line={"width": 0}, showlegend=False,
        hoverinfo="skip",
    )  # fmt: skip
    fig.add_scatter(
        x=dates, y=proj["p10"], mode="lines", line={"width": 0}, fill="tonexty",
        fillcolor=BAND_FILL, name="8 futures out of 10", hoverinfo="skip",
    )  # fmt: skip
    for col, name, dash in (("p90", "Optimistic (p90)", "dash"), ("p10", "Prudent (p10)", "dash")):
        fig.add_scatter(
            x=dates, y=proj[col], name=name, mode="lines",
            line={"color": COLORS["dynamic"], "width": 1, "dash": dash},
            hovertemplate=f"{name}: € %{{y:,.0f}}<extra></extra>",
        )  # fmt: skip
    fig.add_scatter(
        x=dates, y=proj["p50"], name="Median", mode="lines",
        line={"color": COLORS["dynamic"], "width": 2.5},
        hovertemplate="Median: € %{y:,.0f}<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(
        x=dates, y=proj["invested"], name="Money invested (nominal)", mode="lines",
        line={"color": INVESTED_COLOR, "width": 2, "dash": "dot"},
        hovertemplate="Invested: € %{y:,.0f}<extra></extra>",
    )  # fmt: skip
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis={"title": "Wealth (€)", "tickprefix": "€ ", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")
    marks = sorted({y for y in (5, 10, 20, 30, years) if y <= years})
    table = pd.DataFrame(
        [
            {
                "horizon": f"{y} years ({pd.Timestamp.today().year + y})",
                "prudent": proj.loc[y * 12, "p10"],
                "median": proj.loc[y * 12, "p50"],
                "optimistic": proj.loc[y * 12, "p90"],
                "invested": proj.loc[y * 12, "invested"],
            }
            for y in marks
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "horizon": "Horizon",
            "prudent": st.column_config.NumberColumn("Prudent (p10)", format=EURO),
            "median": st.column_config.NumberColumn("Median", format=EURO),
            "optimistic": st.column_config.NumberColumn("Optimistic (p90)", format=EURO),
            "invested": st.column_config.NumberColumn("Money invested", format=EURO),
        },
    )
    hist = (1 + path.twr).prod() ** (12 / len(path.twr)) - 1
    st.caption(
        f"From today's invested portfolio (€ {start_value:,.0f}) plus € {monthly:,.0f} a "
        f"month: {n_paths:,} futures drawn month by month from the {method} DCA's "
        f"historical monthly returns ({hist:+.1%} a year since {path.twr.index[0]:%Y}). "
        "1 future in 10 ends below the prudent line, 1 in 10 above the optimistic one. "
        "The past period includes a long bull market and Bitcoin's rise: these are not "
        "promises. "
        + ("Values in today's euros; " if real else "Nominal values; ")
        + "money invested is shown in nominal euros."
    )


def render() -> None:
    st.caption(
        "Historical backtest: the same monthly amount invested in your sleeves since 2014, "
        "split by target weights (fixed) or with your rebalancing rule (dynamic)."
    )
    cfg = bt.load_backtest_config()
    with st.spinner("Loading histories and running the Enhanced Brown engine (first time ~30 s)…"):
        try:
            rets = _returns()
            first = bt.common_start(rets, cfg)
        except (ValueError, KeyError) as exc:
            logger.warning("DCA backtest unavailable: %s", exc)
            st.error(f"Backtest unavailable (price history missing): {exc}")
            return
    sleeves = get_db().sleeves().set_index("name")["target"]
    targets = {s: float(sleeves.get(s, 0.0)) for s in rets.columns}
    if sum(targets.values()) <= 0:
        st.info("No target weight on the backtested sleeves (Parameters).")
        return
    monthly, start, initial = _settings(rets, first)
    _render_sleeves(cfg, targets)
    window = rets[rets.index >= start]
    paths, table = bt.compare(window, targets, monthly, initial)
    winner = _render_result(paths, table)
    _render_robustness(rets, first, targets, monthly)
    st.divider()
    _render_projection(paths[winner], winner, monthly, cfg.projection_paths)

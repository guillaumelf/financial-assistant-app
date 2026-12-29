"""Performance: portfolio KPIs, performance per sleeve, positions per account."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.portfolio import analytics as an
from src.ui.portfolio.common import EURO, get_db
from src.ui.portfolio.data import Snapshot, load_snapshot, warn_missing_prices

GAIN_COLOR, LOSS_COLOR = "#2a9d8f", "#d1495b"


def _kpis(snap: Snapshot, perf: pd.DataFrame) -> None:
    flows = an.portfolio_flows(snap.transactions, snap.portfolio_ids)
    value = snap.portfolio_value
    dated = [(d, -f) for d, f in zip(flows["date"], flows["net_flow"], strict=True)]
    rate = an.xirr([*dated, (snap.today, value)])
    invested = float(flows["net_flow"].sum())
    gain = value - invested
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio value", f"€ {value:,.0f}")
    c2.metric("Net invested", f"€ {invested:,.0f}", help="Money put in minus money taken out")
    c3.metric("Gain", f"€ {gain:,.0f}", f"{gain / invested:+.1%}" if invested > 0 else None)
    c4.metric(
        "Annual return (money-weighted)",
        "n/a" if pd.isna(rate) else f"{rate:+.1%}",
        help="XIRR of the dated deposits and withdrawals of the portfolio sleeves and "
        "today's value: the yearly rate that the money actually earned.",
    )
    first = flows["date"].min() if not flows.empty else None
    if first is not None:
        st.caption(
            f"Since {first:%d/%m/%Y} · values at today's prices, before tax on unrealised "
            "gains · savings accounts excluded (see Wealth)."
        )


def _sleeve_table(snap: Snapshot, perf: pd.DataFrame) -> None:
    st.subheader("Performance by sleeve")
    names = snap.sleeves.set_index("id")["name"]
    df = perf[perf["sleeve_id"].isin(snap.portfolio_ids)].copy()
    df["sleeve"] = df["sleeve_id"].map(names)
    df["status"] = df["value"].map(lambda v: "held" if v > 0.005 else "sold")
    df = df.sort_values(["status", "value"], ascending=[True, False])
    st.dataframe(
        df[
            [
                "sleeve",
                "value",
                "money_in",
                "money_out",
                "dividends",
                "gain",
                "total_return",
                "annual_return",
                "first_flow",
                "status",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "sleeve": "Sleeve",
            "value": st.column_config.NumberColumn("Value", format=EURO),
            "money_in": st.column_config.NumberColumn(
                "Money in", format=EURO, help="Purchases (incl. arbitrages into the sleeve)"
            ),
            "money_out": st.column_config.NumberColumn(
                "Money out", format=EURO, help="Sales and income paid out of the sleeve"
            ),
            "dividends": st.column_config.NumberColumn("of which income", format=EURO),
            "gain": st.column_config.NumberColumn("Gain", format=EURO),
            "total_return": st.column_config.NumberColumn(
                "Gain / money in", format="percent", help="Simple return on the money put in"
            ),
            "annual_return": st.column_config.NumberColumn(
                "Annual return",
                format="percent",
                help="Money-weighted (XIRR); very noisy below a year of history",
            ),
            "first_flow": st.column_config.DateColumn("Since", format="DD/MM/YYYY"),
            "status": "Status",
        },
    )
    held = df[df["status"] == "held"]
    fig = go.Figure(
        go.Bar(
            x=held["gain"],
            y=held["sleeve"],
            orientation="h",
            marker_color=[GAIN_COLOR if g >= 0 else LOSS_COLOR for g in held["gain"]],
            text=[f"€ {g:,.0f}" for g in held["gain"]],
            textposition="outside",
            hovertemplate="%{y}: € %{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Gain by sleeve (€)",
        height=60 + 38 * len(held),
        margin={"l": 10, "r": 40, "t": 40, "b": 10},
        yaxis={"autorange": "reversed"},
        xaxis={"zeroline": True, "zerolinecolor": "#888"},
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def _positions(snap: Snapshot) -> None:
    st.subheader("Positions")
    pos = snap.positions.copy()
    if pos.empty:
        st.info("No position yet: log an *Opening* or a purchase in Transactions.")
        return
    port = pos[pos["sleeve_id"].isin(snap.portfolio_ids)].copy()
    port["avg_cost"] = port["cost"] / port["units"]
    sleeves = ["All", *sorted(port["sleeve"].unique())]
    c1, c2 = st.columns(2)
    pick = c1.selectbox("Sleeve", sleeves, key="pf_perf_sleeve")
    accounts = ["All", *sorted(port["account"].unique())]
    acc = c2.selectbox("Account", accounts, key="pf_perf_account")
    if pick != "All":
        port = port[port["sleeve"] == pick]
    if acc != "All":
        port = port[port["account"] == acc]
    source = snap.prices.set_index("id")["source"] if not snap.prices.empty else pd.Series()
    port["source"] = port["instrument_id"].map(source).fillna("manual")
    st.dataframe(
        port.sort_values("value", ascending=False)[
            [
                "sleeve",
                "instrument",
                "account",
                "units",
                "avg_cost",
                "price",
                "value",
                "cost",
                "gain",
                "gain_pct",
                "price_date",
                "source",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "sleeve": "Sleeve",
            "instrument": "Instrument",
            "account": "Account",
            "units": st.column_config.NumberColumn("Units", format="%.4g"),
            "avg_cost": st.column_config.NumberColumn("Avg cost", format="€ %.2f"),
            "price": st.column_config.NumberColumn("Price", format="€ %.2f"),
            "value": st.column_config.NumberColumn("Value", format=EURO),
            "cost": st.column_config.NumberColumn("Cost", format=EURO),
            "gain": st.column_config.NumberColumn("Unrealised gain", format=EURO),
            "gain_pct": st.column_config.NumberColumn("Gain %", format="percent"),
            "price_date": st.column_config.DateColumn("Price date", format="DD/MM/YYYY"),
            "source": "Price source",
        },
    )
    st.caption(
        f"{len(port)} lines · value € {port['value'].sum():,.2f} · unrealised gain "
        f"€ {port['gain'].sum():,.2f} (average cost method)."
    )


def render() -> None:
    snap = load_snapshot(get_db())
    warn_missing_prices(snap)
    perf = an.sleeve_performance(snap.transactions, snap.sleeve_values, snap.today)
    _kpis(snap, perf)
    st.divider()
    _sleeve_table(snap, perf)
    st.divider()
    _positions(snap)

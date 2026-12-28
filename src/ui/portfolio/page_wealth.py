"""Financial wealth: everything held, by account / envelope and by asset class."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.ui.portfolio.common import EURO, get_db
from src.ui.portfolio.data import load_snapshot, warn_missing_prices

# Fixed colour per asset class (never re-coloured when a class disappears).
CLASS_COLORS = {
    "Equities": "#3a6ea5",
    "Multi-asset": "#7b5ea7",
    "Gold": "#d4a72c",
    "Bitcoin": "#e07a2e",
    "Real estate": "#8c6d46",
    "Bonds": "#5b9e8f",
    "Cash": "#9aa5b1",
}
OTHER_COLOR = "#c9ced6"


def render() -> None:
    snap = load_snapshot(get_db())
    warn_missing_prices(snap)
    pos = snap.positions.copy()
    if pos.empty:
        st.info("No position yet.")
        return
    sleeves = snap.sleeves.set_index("id")
    pos["asset_class"] = pos["sleeve_id"].map(sleeves["asset_class"]).replace("", "Other")
    pos["in_portfolio"] = pos["sleeve_id"].isin(snap.portfolio_ids)
    total = float(pos["value"].sum())
    invested = float(pos.loc[pos["in_portfolio"], "value"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Financial wealth", f"€ {total:,.0f}")
    c2.metric("Invested portfolio", f"€ {invested:,.0f}", f"{invested / total:.0%} of wealth")
    c3.metric("Savings & current accounts", f"€ {total - invested:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("By asset class")
        # Invested portfolio only: savings and current accounts are not an asset allocation.
        invested_pos = pos[pos["in_portfolio"]]
        by_class = invested_pos.groupby("asset_class")["value"].sum().sort_values(ascending=False)
        fig = go.Figure(
            go.Pie(
                labels=by_class.index,
                values=by_class.to_numpy(),
                hole=0.55,
                sort=False,
                marker={
                    "colors": [CLASS_COLORS.get(c, OTHER_COLOR) for c in by_class.index],
                    "line": {"color": "white", "width": 2},
                },
                textinfo="label+percent",
                hovertemplate="%{label}: € %{value:,.0f} (%{percent})<extra></extra>",
            )
        )
        fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10})
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Invested portfolio (€ {invested:,.0f}): savings and current accounts left out."
        )
    with right:
        st.subheader("By account")
        by_account = (
            pos.groupby("account")["value"].sum().sort_values(ascending=False).reset_index()
        )
        accounts = get_db().accounts().set_index("name")
        by_account["envelope"] = by_account["account"].map(accounts["envelope"])
        by_account["share"] = by_account["value"] / total
        st.dataframe(
            by_account[["account", "envelope", "value", "share"]],
            hide_index=True,
            width="stretch",
            column_config={
                "account": "Account",
                "envelope": "Envelope",
                "value": st.column_config.NumberColumn("Value", format=EURO),
                "share": st.column_config.NumberColumn("Share", format="percent"),
            },
        )
    st.subheader("Detail")
    detail = (
        pos.groupby(["asset_class", "sleeve", "account"])["value"].sum().reset_index()
    ).sort_values(["asset_class", "value"], ascending=[True, False])
    st.dataframe(
        detail,
        hide_index=True,
        width="stretch",
        column_config={
            "asset_class": "Asset class",
            "sleeve": "Sleeve",
            "account": "Account",
            "value": st.column_config.NumberColumn("Value", format=EURO),
        },
    )

"""Allocation & next DCA: target vs actual weights, the month's dynamic DCA by sleeve."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.portfolio import analytics as an
from src.ui.portfolio.common import EURO, get_db
from src.ui.portfolio.data import Snapshot, load_snapshot, warn_missing_prices

# Validated categorical slots in fixed order (one per sleeve, same colour in both donuts);
# beyond 8 sleeves the smallest targets fold into a grey "Other" - never a generated hue.
SLICE_COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)  # fmt: skip
OTHER_COLOR = "#b4bac3"


def pie_groups(alloc: pd.DataFrame) -> pd.DataFrame:
    """Slices shared by the target and actual donuts: the 8 largest targets keep their own
    colour (slot order = the sleeves' order in Parameters, so a sleeve keeps its colour when
    the others change), the rest fold into "Other". Columns: label, target, value, color."""
    df = alloc.reset_index(drop=True)
    n = len(SLICE_COLORS)
    if len(df) > n:
        ranked = df.assign(_pos=df.index).sort_values(["target", "value", "_pos"],
                                                      ascending=[False, False, True])  # fmt: skip
        keep = sorted(ranked.index[: n - 1])
    else:
        keep = list(df.index)
    rest = df.drop(index=keep)
    out = pd.DataFrame(
        {
            "label": df.loc[keep, "name"].to_numpy(),
            "target": df.loc[keep, "target"].to_numpy(),
            "value": df.loc[keep, "value"].to_numpy(),
            "color": list(SLICE_COLORS[: len(keep)]),
        }
    )
    if not rest.empty:
        other = pd.DataFrame(
            {"label": [f"Other ({', '.join(rest['name'])})"], "target": [rest["target"].sum()],
             "value": [rest["value"].sum()], "color": [OTHER_COLOR]}
        )  # fmt: skip
        out = pd.concat([out, other], ignore_index=True)
    return out


def _pie(fig: go.Figure, groups: pd.DataFrame, column: str, col: int, money: bool) -> None:
    shown = groups[groups[column] > 0]
    hover = "%{label}: %{percent}" + (" · € %{value:,.0f}" if money else "") + "<extra></extra>"
    fig.add_trace(
        go.Pie(
            labels=shown["label"],
            values=shown[column],
            hole=0.5,
            sort=False,
            direction="clockwise",
            marker={"colors": list(shown["color"]), "line": {"color": "white", "width": 2}},
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            hovertemplate=hover,
            name="Target" if column == "target" else "Actual",
        ),
        row=1,
        col=col,
    )


def _allocation(alloc: pd.DataFrame) -> None:
    st.subheader("🎯 Target vs actual allocation")
    groups = pie_groups(alloc)
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]],
        subplot_titles=("Target", f"Actual · € {alloc['value'].sum():,.0f}"),
    )  # fmt: skip
    _pie(fig, groups, "target", 1, money=False)
    _pie(fig, groups, "value", 2, money=True)
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        uniformtext={"minsize": 11, "mode": "hide"},  # no unreadable labels on thin slices
        legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"},
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        alloc[["name", "role", "target", "actual", "gap", "value", "gap_eur"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Sleeve",
            "role": "Tactical type",
            "target": st.column_config.NumberColumn("Target", format="percent"),
            "actual": st.column_config.NumberColumn("Actual", format="percent"),
            "gap": st.column_config.NumberColumn("Gap (pts)", format="percent"),
            "value": st.column_config.NumberColumn("Value", format=EURO),
            "gap_eur": st.column_config.NumberColumn(
                "Gap (€)", format=EURO, help="Positive: above target"
            ),
        },
    )


def _where_held(snap: Snapshot, instrument_id: int) -> str:
    pos = snap.positions[snap.positions["instrument_id"] == instrument_id]
    return ", ".join(sorted(pos["account"].unique())) if not pos.empty else "not held yet"


def _dca(snap: Snapshot, alloc: pd.DataFrame, monthly: float) -> None:
    st.subheader("⚖️ Next DCA")
    amount = st.number_input(
        "Amount to invest this month (€)",
        min_value=0.0,
        value=float(max(monthly, 0.0)),
        step=50.0,
        help="Defaults to the monthly DCA of the budget (Parameters).",
        key="pf_dca_amount",
    )
    st.caption(
        "Dynamic rule (as in the spreadsheet): the sleeves below their target get the money "
        "first, pro rata to their shortfall; once every shortfall is filled, the rest is "
        "spread by target weight. The fixed split is shown for comparison."
    )
    plan = an.next_dca(alloc, amount)
    plan["fixed"] = an.fixed_dca(alloc, amount).to_numpy()
    sleeves = snap.sleeves.set_index("id")
    prices = snap.prices.set_index("id")["price"] if not snap.prices.empty else pd.Series()
    rows = []
    for r in plan.itertuples(index=False):
        active = sleeves.loc[r.id, "active_instrument_id"]
        name, price, units, where = "— split by hand —", None, None, ""
        if pd.notna(active):
            aid = int(active)
            name = sleeves.loc[r.id, "active_instrument"]
            price = prices.get(aid)
            units = r.dca / price if price and r.dca > 0 else None
            where = _where_held(snap, aid)
        rows.append({"active": name, "price": price, "units": units, "held_in": where})
    plan = pd.concat([plan.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    st.dataframe(
        plan[
            [
                "name",
                "target",
                "actual",
                "shortfall",
                "dca",
                "fixed",
                "after",
                "active",
                "price",
                "units",
                "held_in",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Sleeve",
            "target": st.column_config.NumberColumn("Target", format="percent"),
            "actual": st.column_config.NumberColumn("Actual", format="percent"),
            "shortfall": st.column_config.NumberColumn("Shortfall", format=EURO),
            "dca": st.column_config.NumberColumn("Dynamic DCA", format=EURO),
            "fixed": st.column_config.NumberColumn("Fixed DCA", format=EURO),
            "after": st.column_config.NumberColumn("Weight after", format="percent"),
            "active": "Buy",
            "price": st.column_config.NumberColumn("Price", format="€ %.2f"),
            "units": st.column_config.NumberColumn("≈ Units", format="%.3f"),
            "held_in": "Held in",
        },
    )
    gap = float(plan["shortfall"].sum())
    st.caption(
        f"Total shortfall € {gap:,.0f}: "
        + (
            "this month's DCA fills every gap and the rest follows the targets."
            if gap < amount
            else f"about {gap / amount:.1f} months of DCA to reach the targets without selling."
            if amount > 0
            else "set an amount to invest."
        )
    )
    manual = plan[(plan["active"] == "— split by hand —") & (plan["dca"] > 0)]
    if not manual.empty:
        st.info(
            "No active instrument for "
            + ", ".join(manual["name"])
            + ": split their amount by hand (Enhanced Brown: follow today's allocation of the "
            "Enhanced Brown tab), or choose an active instrument in Parameters."
        )


def render() -> None:
    db = get_db()
    snap = load_snapshot(db)
    warn_missing_prices(snap)
    alloc = an.allocation(snap.sleeves, snap.sleeve_values)
    if alloc.empty:
        st.info("No sleeve with a target or a position yet.")
        return
    total_target = float(snap.sleeves.loc[snap.sleeves["in_portfolio"] == 1, "target"].sum())
    if total_target < 1 - 1e-9:
        st.warning(f"The targets add up to {total_target:.1%} (Parameters).")
    _allocation(alloc)
    st.divider()
    _dca(snap, alloc, db.monthly_dca())

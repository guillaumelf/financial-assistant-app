"""Allocation & next DCA: target vs actual weights, the month's dynamic DCA by sleeve (bar
chart + table), with the Enhanced Brown sleeve split between its ETFs."""

from __future__ import annotations

import dataclasses
import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.analytics import brown as b
from src.portfolio import analytics as an
from src.portfolio import brown_sleeve as bs
from src.portfolio.dca_backtest import load_backtest_config
from src.ui.portfolio.common import EURO, get_db, series_color
from src.ui.portfolio.data import Snapshot, load_snapshot, warn_missing_prices

logger = logging.getLogger(__name__)
SPLIT_BY_HAND = "— split by hand —"
BROWN_DETAIL = "→ see the Enhanced Brown detail"


def pie_groups(alloc: pd.DataFrame) -> pd.DataFrame:
    """Slices shared by the target and actual donuts: every sleeve, coloured by its order in
    Parameters (so a sleeve keeps its colour when others change). Columns: label, target,
    value, color."""
    df = alloc.reset_index(drop=True)
    return pd.DataFrame(
        {
            "label": df["name"].to_numpy(),
            "target": df["target"].to_numpy(),
            "value": df["value"].to_numpy(),
            "color": [series_color(i) for i in range(len(df))],
        }
    )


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


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _brown_today(zone: str, cost_rate: float) -> tuple[dict[str, float], dict[str, str], str]:
    """Today's winner weights (asset key -> weight), asset labels and quadrant of a zone
    (French tax 0: the sleeve lives on a life-insurance contract)."""
    cfg = dataclasses.replace(b.load_brown_config(zone), tax_rate=0.0, cost_rate=cost_rate)
    res = b.run_brown(cfg, b.load_brown_inputs(cfg))
    reco = res.recommendation()
    by_label = dict(zip(reco["asset"], reco["weight_pct"] / 100.0, strict=True))
    weights = {k: float(by_label[cfg.labels[k]]) for k in cfg.asset_keys}
    return weights, dict(cfg.labels), str(res.inputs.daily_regime["quadrant"])


@dataclasses.dataclass
class BrownDetail:
    sleeve_id: int
    zone: str
    quadrant: str
    plan: pd.DataFrame  # brown_sleeve.brown_dca + price, units, held_in
    missing: list[str]


def _brown_detail(snap: Snapshot, plan: pd.DataFrame) -> BrownDetail | None:
    """The Enhanced Brown sleeve's DCA split between its ETFs (None if not applicable)."""
    try:
        cfg = bs.load_brown_sleeve_config()
    except (KeyError, ValueError, OSError) as exc:
        logger.warning("No brown_sleeve settings: %s", exc)
        return None
    row = plan[plan["name"] == cfg.sleeve]
    if row.empty:
        return None
    sid = int(row["id"].iloc[0])
    mapping = bs.map_instruments(snap.instruments, sid, cfg.assets)
    if not mapping:
        return None
    try:
        with st.spinner(f"Computing today's Enhanced Brown allocation ({cfg.zone})…"):
            weights, labels, quadrant = _brown_today(
                cfg.zone, load_backtest_config().brown_cost_rate
            )
    except Exception as exc:
        logger.warning("Enhanced Brown allocation unavailable: %s", exc)
        st.warning(f"Today's Enhanced Brown allocation is unavailable ({exc}).")
        return None
    detail = bs.brown_dca(
        snap.positions, snap.instruments, sid, weights, mapping, float(row["dca"].iloc[0]), labels
    )
    prices = snap.prices.set_index("id")["price"] if not snap.prices.empty else pd.Series()
    detail["price"] = detail["id"].map(prices)
    detail["units"] = [
        d / p if pd.notna(p) and p and d > 0 else None
        for d, p in zip(detail["dca"], detail["price"], strict=True)
    ]
    detail["held_in"] = [_where_held(snap, int(i)) for i in detail["id"]]
    missing = [labels.get(a, a) for a in bs.missing_assets(weights, mapping)]
    return BrownDetail(sid, cfg.zone, quadrant, detail, missing)


def dca_bars(plan: pd.DataFrame, detail: BrownDetail | None) -> pd.DataFrame:
    """One bar per line to buy this month: label, amount, color, buy (what to buy). Sleeves
    keep their donut colour (order in Parameters); the Enhanced Brown sleeve is replaced by
    its ETFs, all in the sleeve's colour."""
    rows = []
    for i, r in enumerate(plan.itertuples(index=False)):
        color = series_color(i)
        if detail is not None and int(r.id) == detail.sleeve_id:
            for d in detail.plan.itertuples(index=False):
                if d.dca > 0.005:
                    label = f"Brown · {d.name}"
                    rows.append({"label": label, "amount": d.dca, "color": color, "buy": d.name})
        elif r.dca > 0.005:
            buy = r.active if r.active not in (SPLIT_BY_HAND, BROWN_DETAIL) else "split by hand"
            rows.append({"label": r.name, "amount": r.dca, "color": color, "buy": buy})
    out = pd.DataFrame(rows, columns=["label", "amount", "color", "buy"])
    return out.sort_values("amount", ascending=False, ignore_index=True)


def _render_bars(bars: pd.DataFrame) -> None:
    if bars.empty:
        return
    shown = bars.iloc[::-1]  # plotly draws the first category at the bottom
    fig = go.Figure(
        go.Bar(
            x=shown["amount"],
            y=shown["label"],
            orientation="h",
            marker={"color": list(shown["color"]), "cornerradius": 4},
            text=[f"€ {a:,.0f}" for a in shown["amount"]],
            textposition="outside",
            cliponaxis=False,
            customdata=shown["buy"],
            hovertemplate="%{y}<br>€ %{x:,.0f} · buy %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        height=60 + 34 * len(shown),
        margin={"l": 10, "r": 60, "t": 10, "b": 10},
        bargap=0.35,
        xaxis={
            "showgrid": True,
            "gridcolor": "rgba(128,128,128,0.15)",
            "tickprefix": "€ ",
            "zeroline": False,
        },
        yaxis={"automargin": True},
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def _render_brown_detail(detail: BrownDetail) -> None:
    st.markdown("**🧩 Enhanced Brown Portfolio — detail**")
    weights = ", ".join(
        f"{r.label} {r.target:.0%}" for r in detail.plan.itertuples(index=False) if r.target > 0
    )
    st.caption(
        f"Today's {detail.zone} allocation ({detail.quadrant}, winner of the Enhanced Brown "
        f"tab with tax 0 on the life-insurance contract): {weights}. The sleeve's DCA goes "
        "first to the lines below their weight; a line at 0% (to avoid this month) gets "
        "nothing and is not sold."
    )
    if detail.missing:
        st.warning(
            "No instrument of the sleeve for "
            + ", ".join(detail.missing)
            + ": their weight is spread over the other lines (brown_sleeve section of the "
            "Portfolio Tracker defaults)."
        )
    cols = ["label", "name", "target", "actual", "value", "shortfall", "dca", "price", "units"]
    st.dataframe(
        detail.plan[[*cols, "held_in"]],
        hide_index=True,
        width="stretch",
        column_config={
            "label": "Brown asset",
            "name": "Buy",
            "target": st.column_config.NumberColumn("Weight today", format="percent"),
            "actual": st.column_config.NumberColumn("Actual", format="percent"),
            "value": st.column_config.NumberColumn("Value", format=EURO),
            "shortfall": st.column_config.NumberColumn(
                "Shortfall", format=EURO, help="Weight today x sleeve value − current value"
            ),
            "dca": st.column_config.NumberColumn("Dynamic DCA", format=EURO),
            "price": st.column_config.NumberColumn("Price", format="€ %.2f"),
            "units": st.column_config.NumberColumn("≈ Units", format="%.3f"),
            "held_in": "Held in",
        },
    )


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
        name, price, units, where = SPLIT_BY_HAND, None, None, ""
        if pd.notna(active):
            aid = int(active)
            name = sleeves.loc[r.id, "active_instrument"]
            price = prices.get(aid)
            units = r.dca / price if price and r.dca > 0 else None
            where = _where_held(snap, aid)
        rows.append({"active": name, "price": price, "units": units, "held_in": where})
    plan = pd.concat([plan.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    detail = _brown_detail(snap, plan)
    if detail is not None:
        plan.loc[plan["id"] == detail.sleeve_id, "active"] = BROWN_DETAIL
    _render_bars(dca_bars(plan, detail))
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
            "shortfall": st.column_config.NumberColumn(
                "Shortfall",
                format=EURO,
                help="Target value − current value: positive = below target (gets the DCA "
                "first), negative = above target (gets nothing until the gaps are filled).",
            ),
            "dca": st.column_config.NumberColumn("Dynamic DCA", format=EURO),
            "fixed": st.column_config.NumberColumn("Fixed DCA", format=EURO),
            "after": st.column_config.NumberColumn("Weight after", format="percent"),
            "active": "Buy",
            "price": st.column_config.NumberColumn("Price", format="€ %.2f"),
            "units": st.column_config.NumberColumn("≈ Units", format="%.3f"),
            "held_in": "Held in",
        },
    )
    gap = float(plan["shortfall"].clip(lower=0.0).sum())  # money missing below target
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
    if detail is not None:
        _render_brown_detail(detail)
    manual = plan[(plan["active"] == SPLIT_BY_HAND) & (plan["dca"] > 0)]
    if not manual.empty:
        st.info(
            "No active instrument for "
            + ", ".join(manual["name"])
            + ": split their amount by hand, or choose an active instrument in Parameters."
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

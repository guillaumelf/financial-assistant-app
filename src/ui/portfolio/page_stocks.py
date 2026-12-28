"""Stock picking: the stocks held (dashboard columns) and the sleeve vs S&P 500 / MSCI World."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.portfolio import benchmark as bm
from src.portfolio.prices import eur_closes
from src.ui.portfolio.common import EURO, get_db
from src.ui.portfolio.data import Snapshot, load_snapshot, warn_missing_prices

STOCK_SLEEVE = "Stock Picking"
# Fixed colour per series (validated categorical order: blue, orange, teal; invested in grey).
COLORS = {"Stock picking": "#3a6ea5", "S&P 500": "#e07a2e", "MSCI World": "#2a9d8f"}
INVESTED_COLOR = "#8a94a3"
# Donut: validated categorical slots in fixed order, one per stock (by instrument id, so a
# stock keeps its colour when others are bought or sold); beyond 8 stocks the 7 largest are
# shown and the rest fold into "Other" (grey) - never a generated 9th hue.
SLICE_COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)  # fmt: skip
OTHER_COLOR = "#b4bac3"
# Performance column: diverging tint, red below 0, green above, transparent at 0 (full tint
# from +/- 50%); the percentage stays printed, so colour is never the only cue.
PERF_FULL = 0.50
PERF_NEG, PERF_POS = (236, 70, 71), (0, 138, 23)


def _table(snap: Snapshot, sleeve_id: int) -> pd.DataFrame:
    pos = snap.positions[snap.positions["sleeve_id"] == sleeve_id]
    if pos.empty:
        return pd.DataFrame()
    info = snap.instruments.set_index("id")
    rows = []
    for iid, own in pos.groupby("instrument_id"):
        units, cost, value = own["units"].sum(), own["cost"].sum(), own["value"].sum()
        rows.append(
            {
                "iid": int(iid),
                "company": info.loc[iid, "name"],
                "ticker": info.loc[iid, "ticker"],
                "isin": info.loc[iid, "isin"],
                "exchange": info.loc[iid, "exchange"],
                "price": own["price"].iloc[0],
                "units": units,
                "avg_cost": cost / units if units else None,
                "value": value,
                "gain": value - cost,
                "gain_pct": (value - cost) / cost if cost else None,
                "accounts": ", ".join(
                    f"{a.split(' · ')[0]} {u:g}"
                    for a, u in zip(own["account"], own["units"], strict=True)
                ),
            }
        )
    df = pd.DataFrame(rows).sort_values("value", ascending=False)
    df["weight"] = df["value"] / df["value"].sum()
    return df


def _perf_style(v: float) -> str:
    if pd.isna(v):
        return ""
    r, g, b = PERF_POS if v >= 0 else PERF_NEG
    alpha = min(abs(v) / PERF_FULL, 1.0) * 0.55
    return f"background-color: rgba({r}, {g}, {b}, {alpha:.2f})"


TABLE_COLUMNS = [
    "company", "ticker", "isin", "exchange", "price", "units", "avg_cost", "value", "gain",
    "gain_pct", "weight", "accounts",
]  # fmt: skip


def _render_table(df: pd.DataFrame) -> None:
    st.subheader("Stocks held")
    styled = (
        df[TABLE_COLUMNS]
        .style.map(_perf_style, subset=["gain_pct"])
        .format({"gain_pct": "{:+.1%}"}, na_rep="n/a")
    )
    st.dataframe(
        styled,
        hide_index=True,
        width="stretch",
        column_config={
            "company": "Company",
            "ticker": "Ticker",
            "isin": "ISIN",
            "exchange": "Exchange",
            "price": st.column_config.NumberColumn("Price (€)", format="€ %.2f"),
            "units": st.column_config.NumberColumn("Shares", format="%.5g"),
            "avg_cost": st.column_config.NumberColumn("Avg cost (€)", format="€ %.2f"),
            "value": st.column_config.NumberColumn("Value (€)", format=EURO),
            "gain": st.column_config.NumberColumn("Gain / loss (€)", format=EURO),
            "gain_pct": st.column_config.NumberColumn("Performance"),
            "weight": st.column_config.NumberColumn("Weight", format="percent"),
            "accounts": st.column_config.TextColumn("Accounts (shares)"),
        },
    )
    total, gain = df["value"].sum(), df["gain"].sum()
    st.caption(
        f"{len(df)} stocks · € {total:,.2f} · unrealised € {gain:+,.2f} "
        f"({gain / (total - gain):+.1%} on the average cost) · prices: justETF, Yahoo fallback."
    )


def donut_slices(df: pd.DataFrame) -> pd.DataFrame:
    """Slices of the composition donut: every stock up to 8, else the 7 largest + "Other".
    Colours follow the instrument id, not the rank. Columns: label, value, color (largest
    first, "Other" last)."""
    held = df[df["value"] > 0].sort_values("value", ascending=False)
    n = len(SLICE_COLORS)
    shown, rest = (held.iloc[: n - 1], held.iloc[n - 1 :]) if len(held) > n else (held, held[:0])
    slot = {iid: i for i, iid in enumerate(sorted(shown["iid"]))}
    out = pd.DataFrame(
        {
            "label": shown["ticker"].fillna(shown["company"]).to_numpy(),
            "value": shown["value"].to_numpy(),
            "color": [SLICE_COLORS[slot[i]] for i in shown["iid"]],
        }
    )
    if not rest.empty:
        other = pd.DataFrame(
            {"label": [f"Other ({len(rest)})"], "value": [rest["value"].sum()],
             "color": [OTHER_COLOR]}
        )  # fmt: skip
        out = pd.concat([out, other], ignore_index=True)
    return out


def _render_donut(df: pd.DataFrame) -> None:
    st.subheader("Weight of each stock")
    slices = donut_slices(df)
    if slices.empty:
        return
    total = slices["value"].sum()
    fig = go.Figure(
        go.Pie(
            labels=slices["label"],
            values=slices["value"],
            hole=0.55,
            sort=False,
            direction="clockwise",
            marker={"colors": list(slices["color"]), "line": {"color": "white", "width": 2}},
            textinfo="label+percent",
            textposition="outside",
            hovertemplate="%{label}: € %{value:,.0f} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        height=380,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        showlegend=True,
        legend={"orientation": "v", "x": 1.02, "y": 0.5},
        annotations=[
            {"text": f"€ {total:,.0f}", "showarrow": False, "font": {"size": 18}, "x": 0.5,
             "y": 0.5, "xref": "paper", "yref": "paper"}
        ],
    )  # fmt: skip
    st.plotly_chart(fig, width="stretch")


def _render_comparison(snap: Snapshot, sleeve_id: int) -> None:
    st.subheader("Stock picking vs S&P 500 and MSCI World")
    flows = bm.daily_flows(snap.transactions, sleeve_id)
    if flows.empty:
        st.info("No purchase logged in the Stock Picking sleeve yet.")
        return
    today = pd.Timestamp(snap.today)
    with st.spinner("Loading index and stock histories (Yahoo Finance)…"):
        index_closes = eur_closes(tuple(b.ticker for b in bm.BENCHMARKS), "5y")
        held = snap.instruments[snap.instruments["sleeve_id"] == sleeve_id]
        tickers = dict(zip(held["id"].astype(int), held["ticker"], strict=True))
        stock_closes = eur_closes(tuple(t for t in tickers.values() if t), "5y")
    value = float(snap.sleeve_values.get(sleeve_id, 0.0))
    results = {"Stock picking": bm.summary(flows, value, today)}
    paths = {}
    for b in bm.BENCHMARKS:
        if b.ticker not in index_closes.columns:
            st.warning(f"No Yahoo history for {b.label} ({b.ticker}).")
            continue
        paths[b.label] = bm.shadow_path(flows, index_closes[b.ticker])
        results[b.label] = bm.summary(flows, float(paths[b.label]["value"].iloc[-1]), today)

    cols = st.columns(len(results))
    base = results["Stock picking"]["annual_return"]
    for col, (label, r) in zip(cols, results.items(), strict=True):
        delta = None
        if label != "Stock picking" and pd.notna(base) and pd.notna(r["annual_return"]):
            delta = f"stock picking {base - r['annual_return']:+.1%} / yr"
        col.metric(
            f"{label} · value",
            f"€ {r['value']:,.0f}",
            f"gain € {r['gain']:+,.0f} ({r['gain_pct']:+.1%})",
            delta_color="normal",
        )
        col.metric(
            "Annual return (money-weighted)",
            "n/a" if pd.isna(r["annual_return"]) else f"{r['annual_return']:+.1%}",
            delta,
            delta_color="off",
        )
    first = flows.index.min()
    st.caption(
        f"Same money, same dates since {first:%d/%m/%Y}: every purchase in the sleeve buys "
        "the index fund that day, every sale or dividend paid out sells it (accumulating "
        "UCITS ETFs in euros: S&P 500 = SXR8, MSCI World = EUNL). Under a year of history "
        "the annual rates are very noisy; the gains are the fairer comparison."
    )

    fig = go.Figure()
    for label, path in paths.items():
        fig.add_scatter(
            x=path.index,
            y=path["value"],
            name=label,
            mode="lines",
            line={"color": COLORS[label], "width": 2},
            hovertemplate=f"{label}: € %{{y:,.0f}}<extra></extra>",
        )
    any_path = next(iter(paths.values()), None)
    if any_path is not None:
        fig.add_scatter(
            x=any_path.index,
            y=any_path["invested"],
            name="Net invested",
            mode="lines",
            line={"color": INVESTED_COLOR, "width": 2, "dash": "dot", "shape": "hv"},
            hovertemplate="Net invested: € %{y:,.0f}<extra></extra>",
        )
    own = bm.sleeve_path(snap.transactions, sleeve_id, stock_closes, tickers)
    if len(own) > 1:
        fig.add_scatter(
            x=own.index,
            y=own.to_numpy(),
            name="Stock picking",
            mode="lines",
            line={"color": COLORS["Stock picking"], "width": 2.5},
            hovertemplate="Stock picking: € %{y:,.0f}<extra></extra>",
        )
    fig.add_scatter(
        x=[today],
        y=[value],
        name="Stock picking (today)",
        mode="markers",
        marker={
            "color": COLORS["Stock picking"],
            "size": 11,
            "line": {"color": "white", "width": 2},
        },
        hovertemplate="Stock picking today: € %{y:,.0f}<extra></extra>",
    )
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis={"title": "Value (€)", "tickprefix": "€ ", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")
    start = own.index.min() if not own.empty else today
    st.caption(
        "The stock picking curve needs stock-by-stock holdings: it starts on "
        f"{start:%d/%m/%Y} (holdings snapshot / first trade logged per stock). Before that, "
        "only the money moved in and out of the sleeve is known — enter past trades stock by "
        "stock (broker statements) to extend it."
    )


def render() -> None:
    snap = load_snapshot(get_db())
    warn_missing_prices(snap)
    ids = snap.sleeves.set_index("name")["id"]
    if STOCK_SLEEVE not in ids.index:
        st.info(f"No {STOCK_SLEEVE!r} sleeve (Parameters).")
        return
    sleeve_id = int(ids[STOCK_SLEEVE])
    table = _table(snap, sleeve_id)
    if table.empty:
        st.info("No stock held yet: log an *Opening* or a purchase in Transactions.")
    else:
        _render_table(table)
        _render_donut(table)
    st.divider()
    _render_comparison(snap, sleeve_id)

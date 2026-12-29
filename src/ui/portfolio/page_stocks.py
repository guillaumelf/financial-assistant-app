"""Stock picking: the stocks held (dashboard columns) and the sleeve vs S&P 500 / MSCI World."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.portfolio import benchmark as bm
from src.portfolio.prices import eur_closes
from src.ui.portfolio.common import EURO, get_db, series_color
from src.ui.portfolio.data import Snapshot, load_snapshot, warn_missing_prices

STOCK_SLEEVE = "Stock Picking"
# Fixed colour per series (validated categorical order: blue, orange, teal; invested in grey).
COLORS = {"Stock picking": "#3a6ea5", "S&P 500": "#e07a2e", "MSCI World": "#2a9d8f"}
INVESTED_COLOR = "#8a94a3"
RING = {"color": "white", "width": 2}  # surface ring on markers over lines
VIEW_VALUE, VIEW_PERF = "Value (€)", "Performance (growth of 100)"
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
    """Slices of the composition donut: every stock held, largest first. Colours follow the
    instrument id, not the rank, so a stock keeps its colour when others are bought or
    sold. Columns: label, value, color."""
    held = df[df["value"] > 0].sort_values("value", ascending=False)
    slot = {iid: i for i, iid in enumerate(sorted(held["iid"]))}
    return pd.DataFrame(
        {
            "label": held["ticker"].fillna(held["company"]).to_numpy(),
            "value": held["value"].to_numpy(),
            "color": [series_color(slot[i]) for i in held["iid"]],
        }
    )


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
    own = bm.sleeve_path(snap.transactions, sleeve_id, stock_closes, tickers)
    missing = sorted(
        str(t) for t in tickers.values() if t and t not in stock_closes.columns
    )  # fmt: skip
    if missing:
        st.warning(
            f"No Yahoo history for {', '.join(missing)}: the stock picking curve misses them."
        )

    _render_metrics(results)
    start = own.index.min() if len(own) > 1 else flows.index.min()
    indices = _indices(own, paths, flows, start)

    view = st.radio(
        "View",
        [VIEW_VALUE, VIEW_PERF],
        horizontal=True,
        key="picking_comparison_view",
        help="Value: what the money became, with every purchase and sale on the curve. "
        "Performance: the growth of 100 invested, deposits and withdrawals removed "
        "(time-weighted), with the fall from the last peak underneath.",
    )
    if view == VIEW_VALUE:
        _value_chart(snap, sleeve_id, paths, own, today, value)
        st.caption(
            f"Same money, same dates since {flows.index.min():%d/%m/%Y}: every purchase in the "
            "sleeve buys the index fund that day, every sale or dividend paid out sells it "
            "(accumulating UCITS ETFs in euros: S&P 500 = SXR8, MSCI World = EUNL). Triangles = "
            "the sleeve's purchases (up) and sales (down); hover for the detail."
        )
    else:
        _performance_chart(indices)
        st.caption(
            f"Growth of 100 since {start:%d/%m/%Y}, time-weighted: the money added or taken "
            "out does not count as performance, so the three curves compare the stock choices "
            "with simply holding the index. Arbitrage and insurance-contract prices can differ "
            "slightly from the Yahoo closes used here."
        )
    if indices:
        _render_risk_table(indices)
    if len(own) <= 1:
        st.caption(
            "The stock picking curve needs stock-by-stock trades: log the purchases and sales "
            "stock by stock (broker statements) to draw it."
        )
    _render_contributions(snap, sleeve_id)


def _render_metrics(results: dict[str, dict[str, float]]) -> None:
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


def _indices(
    own: pd.Series, paths: dict[str, pd.DataFrame], flows: pd.Series, start: pd.Timestamp
) -> dict[str, pd.Series]:
    """Time-weighted growth of 100 per series, all from the same start."""
    out = {}
    if len(own) > 1:
        out["Stock picking"] = bm.twr_index(own, flows)
    for label, path in paths.items():
        idx = bm.twr_index(path.loc[path.index >= start, "value"], flows)
        if len(idx) > 1:
            out[label] = idx
    return out


def _value_chart(
    snap: Snapshot,
    sleeve_id: int,
    paths: dict[str, pd.DataFrame],
    own: pd.Series,
    today: pd.Timestamp,
    value: float,
) -> None:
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
    if len(own) > 1:
        fig.add_scatter(
            x=own.index,
            y=own.to_numpy(),
            name="Stock picking",
            mode="lines",
            line={"color": COLORS["Stock picking"], "width": 2.5},
            hovertemplate="Stock picking: € %{y:,.0f}<extra></extra>",
        )
        for marker in _trade_markers(snap, sleeve_id, own):
            fig.add_trace(marker)
    fig.add_scatter(
        x=[today],
        y=[value],
        name="Stock picking (today)",
        mode="markers",
        marker={"color": COLORS["Stock picking"], "size": 11, "line": RING},
        hovertemplate="Stock picking today: € %{y:,.0f}<extra></extra>",
    )
    fig.update_layout(
        height=440,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis={"title": "Value (€)", "tickprefix": "€ ", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")


def _trade_markers(snap: Snapshot, sleeve_id: int, own: pd.Series) -> list[go.Scatter]:
    """One triangle per day with purchases (up) / sales (down), on the stock picking curve."""
    trades = bm.sleeve_trades(snap.transactions, sleeve_id)
    if trades.empty:
        return []
    names = snap.instruments.set_index("id")["name"]
    pos = own.index.searchsorted(trades["date"])
    trades = trades[pos < len(own)].assign(day=own.index[pos[pos < len(own)]])
    out = []
    for kind, label, symbol in (
        ("Buy", "Purchases", "triangle-up"),
        ("Sell", "Sales", "triangle-down"),
    ):
        rows = trades[trades["kind"] == kind]
        if rows.empty:
            continue
        days = rows.groupby("day")
        text = days.apply(
            lambda g: "<br>".join(
                f"{names.get(i, i)} € {a:,.0f}"
                for i, a in zip(g["instrument_id"], g["amount"], strict=True)
            ),
            include_groups=False,
        )
        out.append(
            go.Scatter(
                x=text.index,
                y=own.reindex(text.index).to_numpy(),
                name=label,
                mode="markers",
                marker={
                    "symbol": symbol,
                    "size": 12,
                    "color": COLORS["Stock picking"],
                    "line": RING,
                },
                customdata=text.to_numpy(),
                hovertemplate=f"<b>{label}</b><br>%{{customdata}}<extra></extra>",
            )
        )
    return out


def _performance_chart(indices: dict[str, pd.Series]) -> None:
    if not indices:
        st.info("Not enough history yet for the performance view.")
        return
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.06
    )
    for label, idx in indices.items():
        width = 2.5 if label == "Stock picking" else 2
        fig.add_scatter(
            x=idx.index,
            y=idx.to_numpy(),
            name=label,
            legendgroup=label,
            mode="lines",
            line={"color": COLORS[label], "width": width},
            hovertemplate=f"{label}: %{{y:.1f}}<extra></extra>",
            row=1,
            col=1,
        )
        dd = bm.drawdown(idx)
        fig.add_scatter(
            x=dd.index,
            y=dd.to_numpy(),
            name=label,
            legendgroup=label,
            showlegend=False,
            mode="lines",
            line={"color": COLORS[label], "width": 1.5},
            hovertemplate=f"{label}: %{{y:.1%}} below peak<extra></extra>",
            row=2,
            col=1,
        )
    fig.add_hline(y=100, line={"color": INVESTED_COLOR, "width": 1, "dash": "dot"}, row=1, col=1)
    fig.update_yaxes(title_text="Growth of 100", row=1, col=1)
    fig.update_yaxes(title_text="Below peak", tickformat=".0%", row=2, col=1)
    fig.update_layout(
        height=520,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")


def _render_risk_table(indices: dict[str, pd.Series]) -> None:
    rows = []
    for label, idx in indices.items():
        dd = bm.drawdown(idx)
        rows.append(
            {
                "Series": label,
                "Time-weighted return": idx.iloc[-1] / 100 - 1,
                "Max drawdown": dd.min(),
                "Below peak today": dd.iloc[-1],
                "Worst fall since": dd.idxmin(),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Time-weighted return": st.column_config.NumberColumn(format="percent"),
            "Max drawdown": st.column_config.NumberColumn(format="percent"),
            "Below peak today": st.column_config.NumberColumn(format="percent"),
            "Worst fall since": st.column_config.DateColumn(
                "Worst fall (day)", format="DD/MM/YYYY"
            ),
        },
    )


def _render_contributions(snap: Snapshot, sleeve_id: int) -> None:
    contrib = bm.stock_contributions(snap.transactions, sleeve_id, snap.positions)
    if contrib.empty:
        return
    st.markdown("#### Contribution of each stock")
    names = snap.instruments.set_index("id")["name"]
    contrib["stock"] = [
        f"{names.get(i, i)}{'' if h else ' (sold)'}"
        for i, h in zip(contrib["instrument_id"], contrib["held"], strict=True)
    ]
    shown = contrib.iloc[::-1]  # best on top
    rgb = [PERF_POS if g >= 0 else PERF_NEG for g in shown["gain"]]
    lo, hi = float(shown["gain"].min()), float(shown["gain"].max())
    pad = 0.05 * max(hi - lo, 1.0)
    fig = go.Figure(
        go.Bar(
            x=shown["gain"],
            y=shown["stock"],
            orientation="h",
            marker={"color": [f"rgb{c}" for c in rgb], "cornerradius": 4},
            text=[f"€ {g:+,.0f}" for g in shown["gain"]],
            textposition="outside",
            cliponaxis=False,
            customdata=shown[["bought", "sold", "dividends", "value"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>gain € %{x:+,.0f}<br>bought € %{customdata[0]:,.0f}"
            " · sold € %{customdata[1]:,.0f}<br>dividends € %{customdata[2]:,.2f}"
            " · value today € %{customdata[3]:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=60 + 30 * len(shown),
        margin={"l": 10, "r": 60, "t": 10, "b": 10},
        xaxis={
            "title": "Gain (€)",
            "tickprefix": "€ ",
            "zeroline": True,
            # room for the labels printed outside the longest bars on both sides
            "range": [min(lo, 0.0) * 1.3 - pad, max(hi, 0.0) * 1.25 + pad],
        },
        bargap=0.25,
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Gain of each stock since its first purchase: value today + sales + dividends - "
        "purchases, stocks sold since included. The bars add up to the sleeve's gain."
    )
    with st.expander("Detail by stock"):
        st.dataframe(
            contrib[["stock", "bought", "sold", "dividends", "value", "gain"]],
            hide_index=True,
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(format="€ %.2f")
                for c in ("bought", "sold", "dividends", "value", "gain")
            },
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

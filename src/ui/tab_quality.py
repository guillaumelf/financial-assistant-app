"""Tab 1 — Quality Stock Screener: filters, styled table, fundamental drill-down charts."""

from __future__ import annotations

import streamlit as st

from src.analytics import quality as q
from src.charts import quality_plots
from src.data.universes import Universe
from src.data.yf_client import TICKER_ERRORS, fetch_fundamentals, fetch_price_history
from src.ui.common import (
    STATE_QUALITY_TABLE,
    Gradient,
    incomplete_rows,
    render_skipped,
    run_batch,
    style_table,
    ticker_picker,
)

# Fixed colour bounds (notebook `apply_color_gradient`, Net Margin and score bounds added).
GRADIENTS = {
    q.COL_SCORE: Gradient(20, 80),
    q.COL_ROIC: Gradient(5, 25),
    q.COL_FCF_MARGIN: Gradient(10, 40),
    q.COL_OP_MARGIN: Gradient(10, 40),
    q.COL_NET_MARGIN: Gradient(5, 30),
    q.COL_MARGIN_TREND: Gradient(-3, 3),
    q.COL_NET_DEBT_EBITDA: Gradient(-2, 3, reverse=True),
}
FORMATS = {
    q.COL_SCORE: "{:.0f}",
    q.COL_ROIC: "{:.1f}%",
    q.COL_FCF_MARGIN: "{:.1f}%",
    q.COL_OP_MARGIN: "{:.1f}%",
    q.COL_NET_MARGIN: "{:.1f}%",
    q.COL_MARGIN_TREND: "{:+.2f}",
    q.COL_NET_DEBT_EBITDA: "{:.2f}x",
}
METRIC_COLUMNS = [
    q.COL_ROIC,
    q.COL_FCF_MARGIN,
    q.COL_OP_MARGIN,
    q.COL_NET_MARGIN,
    q.COL_MARGIN_TREND,
    q.COL_NET_DEBT_EBITDA,
]


def _render_filters() -> q.QualityFilters:
    cols = st.columns([1.4, 1, 1, 1, 1, 1, 1.2])
    min_score = cols[0].slider("Min Quality Score", 0, 100, 0, step=5)
    kwargs = {"value": None, "step": 1.0, "placeholder": "Any"}
    min_roic = cols[1].number_input("Min ROIC %", **kwargs)
    min_net = cols[2].number_input("Min Net Margin %", **kwargs)
    min_op = cols[3].number_input("Min Operating Margin %", **kwargs)
    min_fcf = cols[4].number_input("Min FCF Margin %", **kwargs)
    max_debt = cols[5].number_input(
        "Max Net Debt / EBITDA", value=None, step=0.5, placeholder="Any"
    )
    with cols[6]:
        st.write("")  # align the toggle with the inputs
        include_na = st.toggle(
            "Include N/A debt",
            value=True,
            help="Keep tickers whose Net Debt / EBITDA is undefined (banks, insurers, "
            "negative or missing EBITDA).",
        )
    return q.QualityFilters(
        min_quality_score=float(min_score) if min_score > 0 else None,
        min_roic=min_roic,
        min_net_margin=min_net,
        min_operating_margin=min_op,
        min_fcf_margin=min_fcf,
        max_net_debt_ebitda=max_debt,
        include_na_debt=include_na,
    )


def _render_drilldown(ticker: str, name: str) -> None:
    st.subheader(f"Fundamentals: {name} ({ticker})")
    try:
        fd = fetch_fundamentals(ticker)
        prices = fetch_price_history(ticker, "10y")
    except TICKER_ERRORS as exc:
        st.error(f"Could not load data for {ticker}: {exc}")
        return
    left, right = st.columns(2)
    left.plotly_chart(
        quality_plots.plot_financial_health(
            q.fcf_vs_net_income(fd), name, fd.info.get("financialCurrency")
        ),
        width="stretch",
    )
    right.plotly_chart(quality_plots.plot_roic_history(q.roic_series(fd), name), width="stretch")
    st.plotly_chart(
        quality_plots.plot_price_vs_net_income(
            prices, q.net_income_annual(fd), name, fd.info.get("currency")
        ),
        width="stretch",
    )


def render(universe: Universe) -> None:
    st.markdown(
        "Scores profitability (ROIC), cash generation (FCF margin), pricing power "
        "(operating margin) and balance-sheet health (Net Debt / EBITDA) on a 0–100 scale."
    )
    batch = run_batch(universe.tickers, q.analyze_quality, "Loading fundamentals")
    table = q.build_quality_table(list(batch.results.values()), universe.tickers)
    st.session_state[STATE_QUALITY_TABLE] = table

    filters = _render_filters()
    filtered = q.apply_quality_filters(table, filters)
    st.caption(f"{len(filtered)} of {len(table)} tickers match · pick a stock below to chart it")

    event = st.dataframe(
        style_table(filtered, GRADIENTS, FORMATS),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"quality_table_{universe.name}",
        column_config={q.COL_TICKER: st.column_config.TextColumn(pinned=True)},
    )
    render_skipped(batch.failures, incomplete_rows(table, METRIC_COLUMNS))

    st.divider()
    row = ticker_picker(event, filtered, key="quality_chart_ticker", label="Stock to chart")
    if row is not None:
        _render_drilldown(str(row[q.COL_TICKER]), str(row[q.COL_NAME]))

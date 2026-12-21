"""Tab 2 — Valuation & Market Timing: Opportunity Score table + regression channel grid."""

from __future__ import annotations

from functools import partial

import streamlit as st

from src.analytics import opportunity as op
from src.charts import timing_plots
from src.data.universes import Universe
from src.data.yf_client import TICKER_ERRORS, fetch_price_history
from src.ui.common import (
    STATE_OPPORTUNITY_TABLE,
    STATE_RISK_FREE_PCT,
    Gradient,
    incomplete_rows,
    render_skipped,
    run_batch,
    style_table,
    ticker_picker,
)

# Fixed colour bounds from the notebook's styled `tableau_timing_final`.
GRADIENTS = {
    op.COL_SCORE: Gradient(20, 90),
    op.COL_ZSCORE: Gradient(-2.5, 2.5, reverse=True),
    op.COL_RSI: Gradient(30, 70, reverse=True),
    op.COL_SHARPE: Gradient(-1, 1),
    op.COL_HIST_GROWTH: Gradient(0, 30),
    op.COL_UPSIDE: Gradient(0, 60),
    op.COL_PEG: Gradient(0.5, 2, reverse=True),
    op.COL_PE_TRAILING: Gradient(10, 40, reverse=True),
    op.COL_PE_FORWARD: Gradient(10, 40, reverse=True),
    op.COL_PE_MEDIAN_3Y: Gradient(0, 40, reverse=True),
    op.COL_PE_MEDIAN_5Y: Gradient(0, 40, reverse=True),
    op.COL_YOY_NI: Gradient(-50, 50),
}
FORMATS = {
    op.COL_SCORE: "{:.1f}",
    op.COL_ZSCORE: "{:+.2f}",
    op.COL_RSI: "{:.1f}",
    op.COL_SHARPE: "{:.2f}",
    op.COL_HIST_GROWTH: "{:+.1f}%",
    op.COL_UPSIDE: "{:+.1f}%",
    op.COL_PEG: "{:.2f}",
    op.COL_PE_TRAILING: "{:.1f}",
    op.COL_PE_FORWARD: "{:.1f}",
    op.COL_PE_MEDIAN_3Y: "{:.1f}",
    op.COL_PE_MEDIAN_5Y: "{:.1f}",
    op.COL_PE_COVERAGE: "{:.1f}",
    op.COL_YOY_NI: "{:+.1f}%",
}
METRIC_COLUMNS = [
    op.COL_PE_TRAILING,
    op.COL_PE_FORWARD,
    op.COL_PE_MEDIAN_3Y,
    op.COL_PE_MEDIAN_5Y,
    op.COL_YOY_NI,
]

SCORE_HELP = """
**Valuation (max 30)** — the better of:
- PEG (Yahoo, fallback 1.5): ≤ 1 → +30 / +20 / +10 if 3y Z-score < 0 / < 1 / < 2; > 2 → −30
- Trailing P/E vs true historical P/E medians: +20 (3y) and +10 (5y) if within 1 point of the
  median, linear malus otherwise. **Forward P/E < 15 grants the full 30 points.**

**Potential** — average of upside to the 5y channel's +2σ band (×1.4) and 3y trend CAGR (×6),
each capped at ±70. Score clipped to 0–100, then:
P/E ≥ 30 → ×0.7, ≥ 50 → ×0.2 · RSI outside [30, 70) → ×0.8 · Sharpe < 0.4 → −10 ·
3y downtrend → ×0.2.
"""


PERIOD_CHOICES = list(op.PERIOD_OFFSETS)  # longest -> shortest


def _period_selector() -> list[str]:
    selected = st.multiselect(
        "Channel periods",
        options=PERIOD_CHOICES,
        default=list(timing_plots.DEFAULT_PERIODS),
        max_selections=timing_plots.MAX_PANELS,
        key="channel_periods",
        help=f"Up to {timing_plots.MAX_PANELS} look-back windows, one panel each.",
    )
    return sorted(selected, key=PERIOD_CHOICES.index)  # always longest -> shortest


def _render_channels(ticker: str, name: str) -> None:
    st.subheader(f"Regression channels: {name} ({ticker})")
    periods = _period_selector()
    if not periods:
        st.info("Select at least one period to draw the regression channels.")
        return
    try:
        history = fetch_price_history(ticker, "10y")
        views = [op.channel_view(history, p) for p in periods]
    except (*TICKER_ERRORS, ValueError) as exc:
        st.error(f"Could not build regression channels for {ticker}: {exc}")
        return
    st.plotly_chart(timing_plots.plot_regression_channels(views, name), width="stretch")


def render(universe: Universe) -> None:
    head, rf_col = st.columns([4, 1])
    with head:
        st.markdown(
            "Combines valuation (PEG, P/E vs history), regression-channel position and momentum "
            "safety checks into a 0–100 **Opportunity Score**."
        )
        with st.popover("How is the score computed?"):
            st.markdown(SCORE_HELP)
    risk_free_pct = rf_col.number_input(
        "Risk-free rate (%)",
        min_value=0.0,
        max_value=15.0,
        value=4.0,
        step=0.25,
        help="Annualised rate used in the 3y Sharpe ratio.",
        key=STATE_RISK_FREE_PCT,
    )

    batch = run_batch(
        universe.tickers,
        partial(op.analyze_opportunity, risk_free_rate=risk_free_pct / 100),
        "Loading prices & valuation",
    )
    table = op.build_opportunity_table(list(batch.results.values()), universe.tickers)
    st.session_state[STATE_OPPORTUNITY_TABLE] = table

    min_score = st.slider("Min Opportunity Score", 0, 100, 0, step=5)
    filtered = table[table[op.COL_SCORE] >= min_score].reset_index(drop=True)
    st.caption(f"{len(filtered)} of {len(table)} tickers match · pick a stock below to chart it")

    event = st.dataframe(
        style_table(filtered, GRADIENTS, FORMATS),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"opportunity_table_{universe.name}",
        column_config={op.COL_TICKER: st.column_config.TextColumn(pinned=True)},
    )
    render_skipped(batch.failures, incomplete_rows(table, METRIC_COLUMNS))

    st.divider()
    row = ticker_picker(event, filtered, key="opportunity_chart_ticker", label="Stock to chart")
    if row is not None:
        _render_channels(str(row[op.COL_TICKER]), str(row[op.COL_NAME]))

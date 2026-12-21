"""Shared Streamlit helpers: batch loading with progress, skipped-ticker notes, table styling."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from pandas.io.formats.style import Styler
from plotly.colors import get_colorscale, sample_colorscale, unlabel_rgb

from src.data.yf_client import BatchResult, fetch_many

# Session-state keys shared with the sidebar agent (phase 6).
STATE_QUALITY_TABLE = "quality_table"
STATE_OPPORTUNITY_TABLE = "opportunity_table"
STATE_MACRO_SUMMARY = "macro_summary"
STATE_UNIVERSE = "universe"
STATE_RISK_FREE_PCT = "risk_free_pct"
STATE_WATCHLIST_OVERRIDE = "session_watchlist_override"  # set by the AI agent


# ---------------------------------------------------------------------------
# Batch loading
# ---------------------------------------------------------------------------


def run_batch[T](tickers: Iterable[str], fn: Callable[[str], T], label: str) -> BatchResult[T]:
    """Fetch/compute ``fn`` for each ticker with an ``st.progress`` bar (removed when done)."""
    tickers = list(tickers)
    slot = st.empty()
    bar = slot.progress(0.0, text=f"{label}: 0/{len(tickers)}")

    def on_progress(done: int, total: int, ticker: str) -> None:
        bar.progress(done / total, text=f"{label}: {done}/{total} ({ticker})")

    result = fetch_many(tickers, fn, on_progress=on_progress)
    slot.empty()
    return result


def render_skipped(failures: Mapping[str, str], incomplete: Mapping[str, list[str]]) -> None:
    """Collapsible note listing failed tickers and tickers with missing metrics."""
    if not failures and not incomplete:
        return
    title = f"Skipped / Incomplete Tickers ({len(failures)} skipped, {len(incomplete)} incomplete)"
    with st.expander(title, expanded=False):
        if failures:
            st.markdown("**Skipped** (no usable Yahoo Finance data):")
            st.dataframe(
                pd.DataFrame({"Ticker": list(failures), "Reason": list(failures.values())}),
                hide_index=True,
                width="stretch",
            )
        if incomplete:
            st.markdown("**Incomplete** (shown with N/A for these metrics):")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Ticker": list(incomplete),
                        "Missing metrics": [", ".join(v) for v in incomplete.values()],
                    }
                ),
                hide_index=True,
                width="stretch",
            )


def incomplete_rows(df: pd.DataFrame, columns: Iterable[str]) -> dict[str, list[str]]:
    """Ticker -> list of ``columns`` that are NaN."""
    cols = [c for c in columns if c in df.columns]
    out: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        missing = [c for c in cols if pd.isna(row[c])]
        if missing:
            out[str(row["Ticker"])] = missing
    return out


# ---------------------------------------------------------------------------
# Table styling (fixed-bound RdYlGn gradients without matplotlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gradient:
    """Fixed-bound colour gradient for one column. ``reverse`` = RdYlGn_r (low is good)."""

    vmin: float
    vmax: float
    reverse: bool = False


_RDYLGN = get_colorscale("RdYlGn")


def _cell_style(value: object, grad: Gradient) -> str:
    if not isinstance(value, int | float | np.floating) or not math.isfinite(float(value)):
        return ""
    pos = (float(value) - grad.vmin) / (grad.vmax - grad.vmin)
    pos = min(max(pos, 0.0), 1.0)
    if grad.reverse:
        pos = 1.0 - pos
    color = sample_colorscale(_RDYLGN, [pos])[0]
    r, g, b = unlabel_rgb(color)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    text = "#1f2328" if luminance > 140 else "#ffffff"
    return f"background-color: {color}; color: {text}"


def style_table(
    df: pd.DataFrame,
    gradients: Mapping[str, Gradient],
    formats: Mapping[str, str],
) -> Styler:
    """Pandas Styler with per-column gradients, number formats and ``N/A`` for missing values."""
    styler = df.style
    for column, grad in gradients.items():
        if column in df.columns:
            styler = styler.map(lambda v, g=grad: _cell_style(v, g), subset=[column])
    present = {c: f for c, f in formats.items() if c in df.columns}
    return styler.format(present, na_rep="N/A")


def clicked_ticker(event: object, df: pd.DataFrame) -> str | None:
    """Ticker of the row clicked in the table, or ``None`` when nothing is selected."""
    rows = getattr(getattr(event, "selection", None), "rows", None) or []
    if not rows or rows[0] >= len(df):
        return None
    return str(df.iloc[rows[0]]["Ticker"])


def ticker_picker(event: object, df: pd.DataFrame, key: str, label: str) -> pd.Series | None:
    """Explicit stock selector for drill-down charts, kept in sync with table row clicks.

    Clicking a table row selects that stock; the selectbox can also be used directly.
    Returns the chosen row of ``df`` (or ``None`` when ``df`` is empty).
    """
    if df.empty:
        return None
    tickers = df["Ticker"].astype(str).tolist()
    names = dict(zip(tickers, df["Name"].astype(str), strict=True))

    clicked = clicked_ticker(event, df)
    last_click_key = f"{key}__last_click"
    if clicked is not None and clicked != st.session_state.get(last_click_key):
        st.session_state[key] = clicked  # a new table click drives the selector
    st.session_state[last_click_key] = clicked
    if st.session_state.get(key) not in tickers:
        st.session_state[key] = tickers[0]  # selection filtered out -> first match

    choice = st.selectbox(
        label,
        options=tickers,
        format_func=lambda t: f"{names[t]} ({t})",
        key=key,
        help="Pick any stock of the filtered table (or click a row in the table).",
    )
    return df.iloc[tickers.index(choice)]

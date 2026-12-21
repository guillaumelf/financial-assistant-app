"""Sidebar: universe selector, personal watchlist editor, cache control.

The Ollama agent chat is added to the sidebar in a later phase.
"""

from __future__ import annotations

import streamlit as st

from src.data import universes
from src.data.universes import Universe, UniverseName
from src.data.yf_client import TICKER_ERRORS, fetch_info
from src.ui.common import STATE_UNIVERSE


def _add_tickers(raw: str, current: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Validate comma/space-separated tickers against Yahoo and add them. Returns errors."""
    updated = dict(current)
    errors: list[str] = []
    for token in raw.replace(",", " ").split():
        try:
            ticker = universes.normalize_ticker(token)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ticker in updated:
            continue
        try:
            info = fetch_info(ticker)
        except TICKER_ERRORS as exc:
            errors.append(f"{ticker}: not found on Yahoo Finance ({type(exc).__name__})")
            continue
        updated[ticker] = str(info.get("shortName") or info.get("longName") or ticker)
    return updated, errors


def _render_watchlist_editor(tickers: dict[str, str], source: str) -> None:
    with st.expander(f"Edit watchlist ({len(tickers)} tickers)", expanded=False):
        with st.form("add_tickers", clear_on_submit=True, border=False):
            raw = st.text_input(
                "Add tickers",
                placeholder="e.g. NVO, MC.PA, 7203.T",
                help="Yahoo Finance symbols, separated by commas or spaces.",
            )
            if st.form_submit_button("Add", width="stretch") and raw.strip():
                with st.spinner("Checking tickers on Yahoo Finance..."):
                    updated, errors = _add_tickers(raw, tickers)
                for err in errors:
                    st.error(err)
                if updated != tickers:
                    universes.save_personal_watchlist(updated)
                    st.rerun()

        to_remove = st.multiselect(
            "Remove tickers",
            options=list(tickers),
            format_func=lambda t: f"{t} — {tickers[t]}",
        )
        col_remove, col_reset = st.columns(2)
        if col_remove.button("Remove", disabled=not to_remove, width="stretch"):
            universes.save_personal_watchlist(
                {t: n for t, n in tickers.items() if t not in to_remove}
            )
            st.rerun()
        if col_reset.button(
            "Reset to default",
            disabled=source == "default",
            width="stretch",
            help="Restore the notebook's default watchlist.",
        ):
            universes.reset_personal_watchlist()
            st.rerun()
        if source == "user":
            st.caption("Custom watchlist saved in `config/user_watchlist.json`.")


def render_sidebar() -> Universe:
    """Draw the sidebar and return the selected universe."""
    with st.sidebar:
        st.header("Universe")
        choice = st.radio(
            "Stock basket",
            options=[u.value for u in UniverseName],
            label_visibility="collapsed",
        )
        with st.spinner("Loading constituents..."):
            universe = universes.get_universe(choice)

        if universe.warning:
            st.warning(universe.warning, icon="⚠️")
        else:
            source_label = {
                "live": "live from Wikipedia",
                "user": "custom",
                "default": "default",
            }.get(universe.source, universe.source)
            st.caption(f"{len(universe.tickers)} tickers · {source_label}")

        if UniverseName(choice) is UniverseName.PERSONAL:
            _render_watchlist_editor(universe.tickers, universe.source)

        st.divider()
        if st.button(
            "🔄 Refresh market data",
            width="stretch",
            help="Clear cached Yahoo Finance data (1h TTL) and reload.",
        ):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.header("AI Agent")
        st.caption("Local Ollama agent — coming in the next phase.")

    st.session_state[STATE_UNIVERSE] = universe
    return universe

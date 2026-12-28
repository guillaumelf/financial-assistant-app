"""Shared helpers of the Portfolio Tracker pages (database handle, editor versions, formats)."""

from __future__ import annotations

import streamlit as st

from src.portfolio.db import DEFAULT_DB_PATH, PortfolioDB

EURO = "€ %.2f"


@st.cache_resource(show_spinner=False)
def get_db() -> PortfolioDB:
    """The local database, created with the default sleeves on first launch."""
    db = PortfolioDB(DEFAULT_DB_PATH)
    db.seed_defaults()
    return db


def editor_key(name: str) -> str:
    """Widget key of a data editor; ``reset_editor`` gives it a fresh state after a save."""
    return f"pf_{name}_v{st.session_state.get(f'pf_{name}_version', 0)}"


def reset_editor(name: str) -> None:
    st.session_state[f"pf_{name}_version"] = st.session_state.get(f"pf_{name}_version", 0) + 1


def flash(message: str) -> None:
    """Show ``message`` once after the next rerun."""
    st.session_state["pf_flash"] = message


def show_flash() -> None:
    message = st.session_state.pop("pf_flash", None)
    if message:
        st.success(message)

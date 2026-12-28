"""Streamlit entrypoint of the Portfolio Tracker (personal investments, local SQLite database).

Run with ``uv run streamlit run portfolio_app.py``.
"""

from __future__ import annotations

import logging

import streamlit as st

from src.ui.portfolio import page_parameters, page_transactions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    st.set_page_config(page_title="Portfolio Tracker", page_icon="💼", layout="wide")
    st.title("💼 Portfolio Tracker")
    st.caption("Personal investments · local database (never leaves this computer) · Yahoo Finance")
    tab_params, tab_tx = st.tabs(["⚙️ Parameters", "📖 Transactions"])
    with tab_params:
        page_parameters.render()
    with tab_tx:
        page_transactions.render()


if __name__ == "__main__":
    main()

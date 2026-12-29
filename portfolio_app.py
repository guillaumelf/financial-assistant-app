"""Streamlit entrypoint of the Portfolio Tracker (personal investments, local SQLite database).

Run with ``uv run streamlit run portfolio_app.py``.
"""

from __future__ import annotations

import logging

import streamlit as st
from dotenv import load_dotenv

from src.ui.portfolio import (
    agent,
    page_allocation,
    page_backtest,
    page_parameters,
    page_performance,
    page_stocks,
    page_transactions,
    page_wealth,
)
from src.ui.portfolio.common import show_flash

load_dotenv()  # OPENROUTER_API_KEY for the agent, from the git-ignored local file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    st.set_page_config(page_title="Portfolio Tracker", page_icon="💼", layout="wide")
    st.title("💼 Portfolio Tracker")
    st.caption(
        "Personal investments · local database (never leaves this computer) · "
        "prices: justETF, Yahoo Finance"
    )
    show_flash()  # e.g. transactions just added from the agent's approval card
    pages = {
        "📊 Performance": page_performance.render,
        "⚖️ Allocation & DCA": page_allocation.render,
        "💎 Stock Picking": page_stocks.render,
        "🏛️ Wealth": page_wealth.render,
        "🔮 Backtest & Projections": page_backtest.render,
        "📖 Transactions": page_transactions.render,
        "⚙️ Parameters": page_parameters.render,
    }
    # A radio (not st.tabs) so only the open page runs: prices are fetched once per page view.
    choice = st.radio("Page", list(pages), horizontal=True, label_visibility="collapsed")
    pages[choice]()
    agent.render()  # sidebar chat, after the page so a long answer never delays it


if __name__ == "__main__":
    main()

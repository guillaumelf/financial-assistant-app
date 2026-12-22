"""Streamlit entrypoint: Investment Decision Support & Macro Regime App."""

from __future__ import annotations

import logging

import streamlit as st
from dotenv import load_dotenv

from src.ui import sidebar, tab_brown, tab_opportunity, tab_picking, tab_quadrants, tab_quality

load_dotenv()  # OPENROUTER_API_KEY etc. from a git-ignored local file, if present
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    st.set_page_config(
        page_title="Investment Decision Support",
        page_icon="📈",
        layout="wide",
    )
    universe = sidebar.render_sidebar()

    st.title("Investment Decision Support & Macro Regimes")
    st.caption(f"Universe: **{universe.name}** · {len(universe.tickers)} tickers · Yahoo Finance")

    tab_q, tab_o, tab_p, tab_m, tab_b = st.tabs(
        [
            "🏆 Quality Screener",
            "🎯 Valuation & Timing",
            "💎 Stock Picking Quality/Value",
            "🧭 Macro Quadrants",
            "🛡️ Enhanced Brown Portfolio",
        ]
    )
    with tab_q:
        tab_quality.render(universe)
    with tab_o:
        tab_opportunity.render(universe)
    with tab_p:
        tab_picking.render()
    with tab_m:
        tab_quadrants.render()
    with tab_b:
        tab_brown.render()

    # Rendered last so the agent reads fresh screener tables and never blocks the tabs.
    sidebar.render_agent_panel()


if __name__ == "__main__":
    main()

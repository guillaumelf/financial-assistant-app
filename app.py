"""Streamlit entrypoint: Equity Decision Support & Macro Regime App."""

from __future__ import annotations

import logging

import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    st.set_page_config(
        page_title="Equity Decision Support",
        page_icon="📈",
        layout="wide",
    )
    st.title("Equity Decision Support & Macro Regimes")

    with st.sidebar:
        st.header("Universe")
        st.info("Universe selector and Ollama agent — coming in a later phase.")

    tab_quality, tab_opportunity, tab_quadrants = st.tabs(
        ["🏆 Quality Screener", "🎯 Valuation & Timing", "🧭 Macro Quadrants"]
    )
    with tab_quality:
        st.info("Quality Stock Screener — coming in a later phase.")
    with tab_opportunity:
        st.info("Valuation & Market Timing Screener — coming in a later phase.")
    with tab_quadrants:
        st.info("Gave-Darcet Macro Quadrants — coming in a later phase.")


if __name__ == "__main__":
    main()

"""Tab 3 — Gave-Darcet macro quadrants with region selector."""

from __future__ import annotations

import streamlit as st

from src.analytics import macro_quadrants as mq
from src.charts import quadrant_plots
from src.data.yf_client import TICKER_ERRORS
from src.ui.common import STATE_MACRO_SUMMARY

QUADRANT_ICONS = {
    mq.Quadrant.DISINFLATIONARY_BOOM: "☀️",
    mq.Quadrant.INFLATIONARY_BOOM: "🔥",
    mq.Quadrant.INFLATIONARY_BUST: "⛈️",
    mq.Quadrant.DEFLATIONARY_BUST: "❄️",
}


def _render_summary(regime: mq.MacroRegime) -> None:
    with st.container(border=True):
        icon = QUADRANT_ICONS[regime.quadrant]
        st.markdown(f"### {icon} Current regime: **{regime.quadrant.value}**")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Growth axis (Equities / Oil vs 7y MA)",
            f"{regime.x_growth:+.1f}%",
            f"{regime.x_change_3m:+.1f} pp over 3 months",
        )
        c2.metric(
            "Inflation axis (Gold / Bonds vs 7y MA)",
            f"{regime.y_inflation:+.1f}%",
            f"{regime.y_change_3m:+.1f} pp over 3 months",
            delta_color="inverse",
        )
        previous = regime.previous_quadrant.value if regime.previous_quadrant else "—"
        c3.metric(
            "Months in regime", regime.months_in_regime, f"previous: {previous}", delta_color="off"
        )
        st.markdown("**Favored assets:** " + " · ".join(regime.favored_assets))
        proxies = ", ".join(f"{role}: `{t}`" for role, t in regime.proxies.items())
        st.caption(
            f"As of {regime.as_of:%d %b %Y} · all proxies quoted in {regime.currency} · {proxies}"
        )


def render() -> None:
    st.markdown(
        "Charles Gave & Didier Darcet framework: **growth** = Equities / Oil and **inflation** = "
        "Gold / Bonds, each measured as the % deviation from its 7-year moving average."
    )
    config = mq.load_macro_config()
    left, right = st.columns([3, 1])
    region = left.radio(
        "Region", mq.available_regions(config), horizontal=True, label_visibility="collapsed"
    )
    months = right.slider("Trail (months)", 12, 36, 24, step=6)

    try:
        with st.spinner(f"Loading {region} market proxies..."):
            regime = mq.get_macro_regime(region, trail_months=months)
    except (mq.MacroDataError, *TICKER_ERRORS) as exc:
        st.error(f"Could not compute the {region} regime: {exc}")
        return
    st.session_state[STATE_MACRO_SUMMARY] = regime.summary()

    _render_summary(regime)
    favored = {name: spec["favored_assets"] for name, spec in config["quadrants"].items()}
    st.plotly_chart(
        quadrant_plots.plot_quadrant_trajectory(regime.trail, region, favored),
        width="stretch",
    )
    st.plotly_chart(
        quadrant_plots.plot_ratio_trends(
            regime.ratios, region, int(config.get("moving_average_years", 7))
        ),
        width="stretch",
    )

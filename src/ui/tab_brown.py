"""Tab 4 — Enhanced Brown Portfolio: quadrant-driven ETF allocation, simulated as a grid."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import brown as b
from src.analytics.macro_quadrants import X_COL, Y_COL, MacroDataError, Quadrant
from src.charts import brown_plots
from src.data.fred_client import FredError
from src.data.yf_client import TICKER_ERRORS
from src.ui.tab_quadrants import QUADRANT_ICONS

METRIC_COLUMNS = {
    "cagr_pct": st.column_config.NumberColumn("CAGR", format="%.1f%%"),
    "volatility_pct": st.column_config.NumberColumn("Volatility", format="%.1f%%"),
    "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "max_drawdown_pct": st.column_config.NumberColumn("Max drawdown", format="%.1f%%"),
    "calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
    "total_return_pct": st.column_config.NumberColumn("Total return", format="%,.0f%%"),
}


@st.cache_data(ttl=3600, show_spinner=False)
def _load_result() -> b.BrownResult:
    cfg = b.load_brown_config()
    return b.run_brown(cfg, b.load_brown_inputs(cfg))


def _render_gold_rule(result: b.BrownResult) -> None:
    """Real 10y rate today and the winner's gold rule (vs the filters it did not pick)."""
    gf, rates = result.cfg.gold_filter, result.inputs.rates
    if gf is None or rates is None:
        return
    now = rates.iloc[-1]
    st.metric(
        "Real 10y rate (gold driver)",
        f"{now[b.REAL_COL]:+.2f}%",
        f"{now[b.REAL_COL] - now[b.REAL_PREV_COL]:+.2f} pp over {gf.lookback_months} months",
        delta_color="inverse",  # a rising real rate is bad news for gold
        help="10-year Treasury yield (^TNX) minus US CPI inflation over 12 months (FRED "
        "CPIAUCSL, latest published print). Gold pays no coupon: it tends to suffer when "
        "the real rate rises.",
    )
    st.caption(f"10y yield {now[b.NOMINAL_COL]:.2f}% − CPI inflation {now[b.CPI_COL]:.2f}%.")
    winner = result.winner_spec().gold_filter
    filters = [result.specs[i].gold_filter for i in result.metrics["id"]]
    calmar = result.metrics.groupby(filters)["calmar"].max()  # best Calmar per rule
    best = {b.GoldFilter(k): float(v) for k, v in calmar.items()}  # groupby yields plain str
    text = f"**Winning gold rule:** {gf.describe(winner)}."
    if winner is b.GoldFilter.NONE:
        would_block = [
            v for v in best if v is not b.GoldFilter.NONE and b.gold_blocked(rates, v, gf)[-1]
        ]
        others = ", ".join(f"{gf.short(v)}: {best[v]:.2f}" for v in best if v is not winner)
        text += (
            f" Real-rate filters lowered the backtest's best Calmar ({others} vs "
            f"{best[winner]:.2f})"
        )
        if would_block:
            text += "; they would exclude gold today"
        text += "."
    elif result.gold_blocked_now():
        text += f" Gold is excluded today: its weight goes to {result.cfg.labels[gf.redirect_to]}."
    st.markdown(text)


def _render_recommendation(result: b.BrownResult) -> None:
    daily = result.inputs.daily_regime
    quadrant = Quadrant(daily["quadrant"])
    regimes = result.inputs.regimes["quadrant"].map(Quadrant)
    held_quadrant = regimes.iloc[-2]  # regime read at the last completed month-end
    reco = result.recommendation()
    keys_by_label = {label: key for key, label in result.cfg.labels.items()}

    with st.container(border=True):
        left, right = st.columns([2, 3])
        with left:
            st.markdown(f"### {QUADRANT_ICONS[quadrant]} Today: **{quadrant.value}**")
            c1, c2 = st.columns(2)
            c1.metric("Growth axis", f"{daily[X_COL]:+.1f}%")
            c2.metric("Inflation axis", f"{daily[Y_COL]:+.1f}%")
            st.caption(
                f"Regime as of {pd.Timestamp(daily['date']):%d %b %Y} "
                "(Tab 3 method, United States)."
            )
            if held_quadrant != quadrant:
                st.warning(
                    f"The quadrant changed since the last month-end ({held_quadrant.value}). "
                    "The strategy rebalances at the next month-end close."
                )
            avoided = result.cfg.quadrants[quadrant].avoid
            if avoided:
                st.markdown("**Avoid:** " + " · ".join(result.cfg.labels[a] for a in avoided))
            _render_gold_rule(result)
        with right:
            st.markdown("**Recommended allocation (winning strategy)**")
            st.plotly_chart(
                brown_plots.plot_recommendation(reco, keys_by_label),
                width="stretch",
                config={"displayModeBar": False},
            )


def _render_scorecard(result: b.BrownResult) -> None:
    refs = result.reference_metrics
    win, spx = refs.loc["Enhanced Brown (winner)"], refs.loc["S&P 500 (buy & hold)"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "CAGR", f"{win['cagr_pct']:.1f}%", f"{win['cagr_pct'] - spx['cagr_pct']:+.1f} pp vs S&P 500"
    )
    c2.metric(
        "Max drawdown",
        f"{win['max_drawdown_pct']:.1f}%",
        f"{win['max_drawdown_pct'] - spx['max_drawdown_pct']:+.1f} pp vs S&P 500",
    )
    c3.metric("Calmar", f"{win['calmar']:.2f}", f"{win['calmar'] - spx['calmar']:+.2f} vs S&P 500")
    c4.metric("Sharpe", f"{win['sharpe']:.2f}", f"{win['sharpe'] - spx['sharpe']:+.2f} vs S&P 500")
    st.dataframe(refs, column_config=METRIC_COLUMNS, width="stretch")


def render() -> None:
    st.markdown(
        "Harry Browne's Permanent Portfolio holds stocks, long bonds, gold and cash in equal "
        "parts. This **enhanced** version tilts the mix towards the assets favoured by the current "
        "Gave-Darcet quadrant (Tab 3) and avoids the ones it penalises — never gold and long "
        "bonds together. Hundreds of weightings are simulated (monthly rebalancing, 0.1% cost on "
        "traded amounts); the one with the best **Calmar ratio** (CAGR / max drawdown) gives the "
        "recommended allocation."
    )
    try:
        with st.spinner("Loading ETF prices and simulating every strategy..."):
            result = _load_result()
    except (b.BrownConfigError, MacroDataError, FredError, ValueError, *TICKER_ERRORS) as exc:
        st.error(f"Could not run the simulation: {exc}")
        return

    _render_recommendation(result)
    st.info(
        f"**In-sample selection.** The winner is picked among {len(result.specs)} strategies on "
        f"the very period it is evaluated on ({result.dates[0]:%b %Y} – {result.dates[-1]:%b %Y}), "
        "so its past performance overstates what to expect. The period is a long equity bull "
        "market, which flatters the leveraged Nasdaq-100 sleeve.",
        icon="⚠️",
    )
    if result.unobserved:
        names = ", ".join(q.value for q in result.unobserved)
        st.caption(
            f"Never observed in the window: **{names}** — its weights use the middle grid value "
            "(not optimised)."
        )

    _render_scorecard(result)
    st.plotly_chart(brown_plots.plot_equity_drawdown_regimes(result), width="stretch")
    st.plotly_chart(brown_plots.plot_quadrant_weights(result), width="stretch")
    counts = b.regime_counts(result.inputs.regimes)
    st.caption("Months per quadrant: " + " · ".join(f"{q}: {n}" for q, n in counts.items()))
    st.plotly_chart(brown_plots.plot_strategy_cloud(result), width="stretch")
    with st.expander("Assets & method"):
        assets = pd.DataFrame(
            {
                "Asset": [result.cfg.labels[k] for k in result.cfg.asset_keys],
                "Ticker": [result.cfg.assets[k] for k in result.cfg.asset_keys],
            }
        )
        st.dataframe(assets, hide_index=True, width="stretch")
        proxies = ", ".join(f"{role}: `{tk}`" for role, tk in result.inputs.proxies.items())
        st.caption(
            f"Data: {proxies}. The quadrant read at each month-end close sets the "
            "weights held during the next month (no look-ahead). Total returns from Yahoo "
            "adjusted closes; benchmark = SPY buy & hold. Real 10y rate = 10y yield minus "
            "US CPI inflation (FRED, each print counted from the month after it refers to). "
            "Edit `config/brown_portfolio.json` to "
            "change assets, quadrant templates or the grid."
        )

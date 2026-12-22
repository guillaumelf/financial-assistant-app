"""Tab 5 — Enhanced Brown Portfolio: quadrant-driven ETF allocation, simulated as a grid."""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from src.analytics import brown as b
from src.analytics.macro_quadrants import X_COL, Y_COL, MacroDataError, Quadrant
from src.charts import brown_plots
from src.data.yf_client import TICKER_ERRORS
from src.ui.tab_quadrants import QUADRANT_ICONS

METRIC_COLUMNS = {
    "cagr_pct": st.column_config.NumberColumn("CAGR", format="%.1f%%"),
    "volatility_pct": st.column_config.NumberColumn("Volatility", format="%.1f%%"),
    "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "max_drawdown_pct": st.column_config.NumberColumn("Max drawdown", format="%.1f%%"),
    "calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
    "total_return_pct": st.column_config.NumberColumn("Total return", format="%.0f%%"),
    "costs_usd": st.column_config.NumberColumn("Trading costs paid", format="dollar"),
    "taxes_usd": st.column_config.NumberColumn(
        "Taxes paid",
        format="dollar",
        help="Flat tax paid on gains realised when rebalancing. The tax still "
        "due on unrealised gains is already deducted from the liquidation value.",
    ),
    "rank": st.column_config.NumberColumn("Rank", format="%d"),
    "weighting": st.column_config.TextColumn("Weighting"),
    "rebalancing": st.column_config.TextColumn("Rebalancing"),
    "strategy": st.column_config.TextColumn("Best weights", width="large"),
}


@st.cache_data(ttl=3600, show_spinner=False)
def _load_inputs() -> b.BrownInputs:
    return b.load_brown_inputs(b.load_brown_config())


@st.cache_data(ttl=3600, show_spinner=False)
def _run(tax_rate: float, cost_rate: float, objective: str) -> b.BrownResult:
    cfg = dataclasses.replace(b.load_brown_config(), tax_rate=tax_rate, cost_rate=cost_rate)
    return b.run_brown(cfg, _load_inputs(), objective=b.Objective(objective))


def _next_trade(rule: b.Rebalance, today: pd.Timestamp) -> str:
    if rule is b.Rebalance.MONTHLY:
        return f"at the {today:%B %Y} month-end close"
    if rule is b.Rebalance.QUARTERLY:
        quarter_end = pd.Timestamp(year=today.year, month=((today.month - 1) // 3 + 1) * 3, day=1)
        return f"at the {quarter_end:%B %Y} month-end close (every 3 months)"
    if rule is b.Rebalance.YEARLY:
        return f"at the December {today.year} close (once a year)"
    if rule.threshold is not None:
        return (
            f"only when a month-end target weight has moved more than {rule.threshold:.0%} "
            "of the portfolio since the last trade"
        )
    return "only when the month-end quadrant changes"


def _render_recommendation(result: b.BrownResult) -> None:
    daily = result.inputs.daily_regime
    quadrant = Quadrant(daily["quadrant"])
    regimes = result.inputs.regimes["quadrant"].map(Quadrant)
    last_close_quadrant = regimes.iloc[-2]  # regime read at the last completed month-end
    spec = result.winner_spec()
    reco = result.recommendation()
    keys_by_label = {label: key for key, label in result.cfg.labels.items()}
    today = pd.Timestamp(daily["date"])

    with st.container(border=True):
        left, right = st.columns([2, 3])
        with left:
            st.markdown(f"### {QUADRANT_ICONS[quadrant]} Today: **{quadrant.value}**")
            c1, c2 = st.columns(2)
            c1.metric("Growth axis", f"{daily[X_COL]:+.1f}%")
            c2.metric("Inflation axis", f"{daily[Y_COL]:+.1f}%")
            st.caption(f"Regime as of {today:%d %b %Y} (Macro Quadrants method, United States).")
            avoided = result.cfg.quadrants[quadrant].avoid
            if avoided:
                st.markdown("**Avoid:** " + " · ".join(result.cfg.labels[a] for a in avoided))
            st.markdown(
                f"**Winning rule:** {spec.weighting.label} · rebalanced "
                f"{spec.rebalance.label.lower()} — next trade {_next_trade(spec.rebalance, today)}."
            )
            if spec.weighting is b.Weighting.DYNAMIC:
                lo, hi = spec.share_range
                st.caption(
                    f"Priority sleeve today: {result.today_share():.0%} (from {lo:.0%} near the "
                    f"axes to {hi:.0%} deep in the corner)."
                )
            if last_close_quadrant != quadrant:
                st.warning(
                    f"The quadrant changed since the last month-end "
                    f"({last_close_quadrant.value}): the portfolio only moves at its next trade."
                )
        with right:
            st.markdown("**Target allocation for today's regime (winning strategy)**")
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


def _render_best_by_rule(result: b.BrownResult) -> None:
    with st.expander("Best strategy for each weighting type and rebalancing rule"):
        columns = [
            "rank",
            "weighting",
            "rebalancing",
            "cagr_pct",
            "max_drawdown_pct",
            "calmar",
            "costs_usd",
            "taxes_usd",
            "strategy",
        ]
        best = result.best_by_rule()[columns]
        best["strategy"] = best["strategy"].str.rsplit(" · ", n=1).str[0]  # rule has its column
        st.dataframe(
            best,
            column_config=METRIC_COLUMNS,
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Rank among all strategies (1 = winner). *Fixed per quadrant*: one priority share per "
            "quadrant (D-Boom / I-Boom / I-Bust / D-Bust). *Driven by coordinates*: the priority "
            "share grows from its minimum near the axes to its maximum deep in the quadrant's "
            "corner. *mix* = split of two-asset priorities (Gold/equities, Energy/T-bills); "
            "*I-Boom QLD x%* = share of the portfolio moved from the S&P 500 to the Nasdaq-100 x2 "
            "in an inflationary boom (capped at 10%)."
        )


def render() -> None:
    st.markdown(
        "Harry Browne's Permanent Portfolio holds stocks, long bonds, gold and cash in equal "
        "parts. This **enhanced** version tilts the mix towards the assets favoured by the "
        "current Gave-Darcet quadrant (Macro Quadrants tab) and avoids the ones it penalises — "
        "never gold and long bonds together. Thousands of variants (weights, rebalancing rule) "
        "are simulated on a French taxable account (CTO); the best one for the chosen objective — "
        "**Calmar ratio** (CAGR / max drawdown, default) or **CAGR** — gives the recommended "
        "allocation."
    )
    cfg = b.load_brown_config()
    c1, c2, c3 = st.columns([1, 1, 1])
    tax_pct = c1.slider(
        "French flat tax (PFU)",
        0.0,
        40.0,
        round(cfg.tax_rate * 100, 1),
        step=0.1,
        format="%.1f%%",
        help="Accumulating ETFs: nothing is taxed until a sale. Applied to the capital "
        "gains realised when rebalancing (net of carried-forward losses); values are shown "
        "as if everything were sold, after tax.",
    )
    cost_pct = c2.slider(
        "Trading costs (% of each traded amount)",
        0.0,
        2.0,
        round(cfg.cost_rate * 100, 2),
        step=0.05,
        format="%.2f%%",
        help="All-in cost on a CTO: brokerage fee, EUR/USD conversion and bid-ask spread.",
    )
    objective = c3.radio(
        "Pick the winner by",
        list(b.Objective),
        index=0,
        format_func=lambda o: o.label,
        help="Calmar rewards return per unit of worst loss (smoother ride). CAGR only looks at "
        "the final return, whatever the drawdowns on the way.",
    )
    try:
        with st.spinner("Loading ETF prices and simulating every strategy..."):
            result = _run(round(tax_pct / 100, 4), round(cost_pct / 100, 5), objective.value)
    except (b.BrownConfigError, MacroDataError, ValueError, *TICKER_ERRORS) as exc:
        st.error(f"Could not run the simulation: {exc}")
        return

    _render_recommendation(result)
    st.info(
        f"**In-sample selection.** The winner is picked among {len(result.specs):,} strategies "
        f"on the very period it is evaluated on ({result.dates[0]:%b %Y} – "
        f"{result.dates[-1]:%b %Y}), so its past performance overstates what to expect. After "
        "2009 the period is mostly an equity bull market, which flatters the leveraged "
        "Nasdaq-100 sleeve."
        + (
            " Maximising CAGR ignores the drawdowns: expect deeper losses than the Calmar winner."
            if result.objective is b.Objective.CAGR
            else ""
        ),
        icon="⚠️",
    )
    if result.unobserved:
        names = ", ".join(q.value for q in result.unobserved)
        st.caption(
            f"Never observed in the window: **{names}** — fixed weights use the middle grid "
            "value there (not optimised)."
        )

    _render_scorecard(result)
    st.plotly_chart(brown_plots.plot_equity_drawdown_regimes(result), width="stretch")
    _render_best_by_rule(result)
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
            f"Regime proxies: {proxies}. The quadrant read at a month-end close sets the "
            "targets; trades only happen on the strategy's rebalancing dates (calendar "
            "quarter-ends, December, a quadrant change, or a target weight that has moved "
            "more than 5 / 10 points since the last trade). A held asset never weighs less than "
            f"{result.cfg.min_weight:.0%}: smaller lines are dropped and their weight is spread "
            "over the other assets pro rata. Taxes: average cost basis (PMP), "
            "realised losses carried forward without expiry; ETFs treated as accumulating "
            "(dividends reinvested in the fund, no tax before a sale). Total returns from "
            "Yahoo adjusted closes. Benchmark = SPY bought "
            "once and held; classic Brown 25x4 rebalanced once a year. Edit "
            "`config/brown_portfolio.json` to change assets, quadrant templates or the grid."
        )

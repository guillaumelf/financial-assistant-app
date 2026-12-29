"""Tab 5 — Enhanced Brown Portfolio: quadrant-driven ETF allocation, simulated as a grid."""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from src.analytics import brown as b
from src.analytics.macro_quadrants import X_COL, Y_COL, MacroDataError, Quadrant
from src.charts import brown_plots
from src.data.composite import describe
from src.data.yf_client import TICKER_ERRORS
from src.ui.tab_quadrants import QUADRANT_ICONS

ZONE_KEY = "brown_zone"
MONEY_FORMATS = {"USD": "dollar", "EUR": "euro"}
BASE_COLUMNS = {
    "cagr_pct": st.column_config.NumberColumn("CAGR", format="%.1f%%"),
    "volatility_pct": st.column_config.NumberColumn("Volatility", format="%.1f%%"),
    "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "max_drawdown_pct": st.column_config.NumberColumn("Max drawdown", format="%.1f%%"),
    "calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
    "total_return_pct": st.column_config.NumberColumn("Total return", format="%.0f%%"),
    "rank": st.column_config.NumberColumn("Rank", format="%d"),
    "weighting": st.column_config.TextColumn("Weighting"),
    "rebalancing": st.column_config.TextColumn("Rebalancing"),
    "strategy": st.column_config.TextColumn("Best weights", width="large"),
}


def _metric_columns(cfg: b.BrownConfig) -> dict:
    money = MONEY_FORMATS.get(cfg.currency, "localized")
    return BASE_COLUMNS | {
        "costs": st.column_config.NumberColumn("Trading costs paid", format=money),
        "taxes": st.column_config.NumberColumn(
            "Taxes paid",
            format=money,
            help="Flat tax paid on gains realised when rebalancing. The tax still "
            "due on unrealised gains is already deducted from the liquidation value.",
        ),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def _load_inputs(zone: str) -> b.BrownInputs:
    return b.load_brown_inputs(b.load_brown_config(zone))


@st.cache_data(ttl=3600, show_spinner=False)
def _run(zone: str, tax_rate: float, cost_rate: float, objective: str) -> b.BrownResult:
    cfg = dataclasses.replace(b.load_brown_config(zone), tax_rate=tax_rate, cost_rate=cost_rate)
    return b.run_brown(cfg, _load_inputs(zone), objective=b.Objective(objective))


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
            f"only when a month-end target weight has moved by {rule.threshold:.0%} "
            "of the portfolio or more since the last trade"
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
            st.caption(
                f"Regime as of {today:%d %b %Y} (Macro Quadrants method, {result.cfg.region})."
            )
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
                    f"axes to {hi:.0%} deep in the corner), weights rounded to "
                    f"{result.cfg.weight_step:.0%} steps."
                )
            months = result.cfg.gold.trend_months
            trend = "above" if result.gold_trend_up() else "below"
            st.caption(
                f"**Gold rule of the winner:** {spec.gold_label.lower()}. Gold is {trend} its "
                f"{months}-month moving average today"
                + (
                    " — the trend filter keeps it out of the portfolio."
                    if spec.gold_filter and not result.gold_trend_up()
                    else "."
                )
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
    cfg = result.cfg
    refs = result.reference_metrics
    win, bench = refs.loc[b.WINNER_NAME], refs.loc[cfg.benchmark_name]
    vs = f"vs {cfg.benchmark_label}"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "CAGR", f"{win['cagr_pct']:.1f}%", f"{win['cagr_pct'] - bench['cagr_pct']:+.1f} pp {vs}"
    )
    c2.metric(
        "Max drawdown",
        f"{win['max_drawdown_pct']:.1f}%",
        f"{win['max_drawdown_pct'] - bench['max_drawdown_pct']:+.1f} pp {vs}",
    )
    c3.metric("Calmar", f"{win['calmar']:.2f}", f"{win['calmar'] - bench['calmar']:+.2f} {vs}")
    c4.metric("Sharpe", f"{win['sharpe']:.2f}", f"{win['sharpe'] - bench['sharpe']:+.2f} {vs}")
    st.dataframe(refs, column_config=_metric_columns(cfg), width="stretch")


def _render_best_by_rule(result: b.BrownResult) -> None:
    with st.expander("Best strategy for each weighting type and rebalancing rule"):
        columns = [
            "rank",
            "weighting",
            "rebalancing",
            "cagr_pct",
            "max_drawdown_pct",
            "calmar",
            "costs",
            "taxes",
            "strategy",
        ]
        best = result.best_by_rule()[columns]
        best["strategy"] = best["strategy"].str.rsplit(" · ", n=1).str[0]  # rule has its column
        st.dataframe(
            best,
            column_config=_metric_columns(result.cfg),
            hide_index=True,
            width="stretch",
        )
        caption = (
            "Rank among all strategies (1 = winner). *Fixed per quadrant*: one priority share per "
            "quadrant (D-Boom / I-Boom / I-Bust / D-Bust). *Driven by coordinates*: the priority "
            "share grows from its minimum near the axes to its maximum deep in the quadrant's "
            "corner. *mix* = split of two-asset priorities (Gold/equities, Energy/cash)"
        )
        if "NDX2X" in result.cfg.assets:
            caption += (
                "; *I-Boom QLD x%* = share of the portfolio moved from the S&P 500 to the "
                "Nasdaq-100 x2 in an inflationary boom (capped at 10%)"
            )
        st.caption(caption + ".")


def _render_gold_rules(result: b.BrownResult) -> None:
    """Every gold rule's best strategy: the backtest, not a conviction, picks the rule."""
    st.markdown("**Gold rules compared** — best strategy for each rule")
    columns = ["gold_rule", "rank", "cagr_pct", "max_drawdown_pct", "calmar", "sharpe", "taxes"]
    best = result.best_by_gold_rule()[columns]
    st.dataframe(
        best,
        column_config=_metric_columns(result.cfg)
        | {"gold_rule": st.column_config.TextColumn("Gold rule", width="medium")},
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"*Trend filter*: no gold while its month-end close is below the mean of its last "
        f"{result.cfg.gold.trend_months} month-end closes (read at each month-end, like the "
        "quadrant; with *on quadrant change* rebalancing it only acts at a quadrant change). "
        "*Cap*: gold never weighs more than this share of the portfolio. Gold taken out goes to "
        "the other held assets pro rata. Each rule is crossed with every weighting and "
        "rebalancing rule; rank 1 = overall winner."
    )


def _render_method(result: b.BrownResult) -> None:
    cfg = result.cfg
    with st.expander("Assets & method"):
        history = {k: describe(cfg.series_of(k)) for k in cfg.asset_keys if k in cfg.series}
        assets = pd.DataFrame(
            {
                "Asset": [cfg.labels[k] for k in cfg.asset_keys],
                "Ticker": [cfg.assets[k] for k in cfg.asset_keys],
            }
        )
        if history:
            assets["Backtest series (oldest → newest)"] = [
                history.get(k, cfg.assets[k]) for k in cfg.asset_keys
            ]
        st.dataframe(assets, hide_index=True, width="stretch")
        proxies = ", ".join(f"{role}: `{tk}`" for role, tk in result.inputs.proxies.items())
        notes = [
            f"Regime proxies ({cfg.region}): {proxies}. The quadrant read at a month-end close "
            "sets the targets; trades only happen on the strategy's rebalancing dates (calendar "
            "quarter-ends, December, a quadrant change, or a target weight that has moved by 5 / "
            "10 points or more since the last trade).",
            f"Target weights are rounded to multiples of {cfg.weight_step:.0%} (largest "
            f"remainder); a held asset never weighs less than {cfg.min_weight:.0%}: smaller "
            "lines are dropped and their weight is spread over the other assets pro rata.",
            "Taxes: average cost basis (PMP), realised losses carried forward without expiry; "
            "ETFs treated as accumulating (dividends reinvested in the fund, no tax before a "
            "sale). Total returns from Yahoo adjusted closes.",
            f"Benchmark = {cfg.benchmark_label} (`{cfg.benchmark}`) bought once and held; classic "
            "Brown 25x4 rebalanced once a year.",
        ]
        if history:
            notes.append(
                f"Values in {cfg.currency}. Before an ETF was listed, the backtest chains its "
                "proxy's returns: dollar funds converted at the EUR/USD rate (currency risk "
                "kept), and the dollar-hedged bond proxy made euro-hedged by adding the euro "
                "minus dollar short-rate gap (XEON.DE vs BIL returns), as a currency hedge does. "
                "One-day bad ticks undone the next day are ignored."
            )
        notes.append(
            "Edit `config/brown_portfolio.json` to change zones, assets, quadrant templates or "
            "the grid."
        )
        st.caption(" ".join(notes))


def render() -> None:
    st.markdown(
        "Harry Browne's Permanent Portfolio holds stocks, long bonds, gold and cash in equal "
        "parts. This **enhanced** version tilts the mix towards the assets favoured by the "
        "current Gave-Darcet quadrant (Macro Quadrants tab) and avoids the ones it penalises — "
        "never gold and long bonds together. Tens of thousands of variants (weights, gold rule, "
        "rebalancing rule) are simulated on a French taxable account (CTO); the best one for the "
        "chosen objective — "
        "**Calmar ratio** (CAGR / max drawdown, default) or **CAGR** — gives the recommended "
        "allocation, in steps of 5%."
    )
    zones = b.available_zones()
    zone = st.radio(
        "Portfolio zone",
        zones,
        horizontal=True,
        key=ZONE_KEY,
        format_func=lambda z: {
            "United States": "🗽 United States — US ETFs in USD (incl. Nasdaq-100 x2)",
            "Global (EUR)": "🌍 Global — UCITS ETFs in EUR (world equities, hedged world bonds)",
        }.get(z, z),
        help="United States: the regime and every asset are American, values in dollars. "
        "Global: the regime is read on world proxies and the portfolio holds euro-listed "
        "UCITS ETFs a French investor can buy (MSCI ACWI, world government bonds hedged in "
        "euros, gold and world energy in euros, euro overnight rate as cash).",
    )
    cfg = b.load_brown_config(zone)
    c1, c2, c3 = st.columns([1, 1, 1])
    tax_pct = c1.slider(
        "French flat tax (PFU)",
        0.0,
        40.0,
        round(cfg.tax_rate * 100, 1),
        step=0.1,
        format="%.1f%%",
        help="Default 0%: a life-insurance contract (switches are not taxed). On a CTO, "
        "use 31.4%: applied to the capital gains realised when rebalancing (net of "
        "carried-forward losses; accumulating ETFs, nothing taxed before a sale), values "
        "shown as if everything were sold, after tax.",
    )
    cost_pct = c2.slider(
        "Trading costs (% of each traded amount)",
        0.0,
        2.0,
        round(cfg.cost_rate * 100, 2),
        step=0.05,
        format="%.2f%%",
        help="All-in cost of each trade: default 0.1% on a life-insurance contract "
        "(spread); about 0.5% on a CTO (brokerage fee, currency conversion, spread). The "
        "Portfolio Tracker uses the defaults.",
    )
    objective = c3.radio(
        "Pick the winner by",
        list(b.Objective),
        index=list(b.Objective).index(cfg.objective),
        format_func=lambda o: o.label,
        help="Calmar rewards return per unit of worst loss (smoother ride). CAGR only looks at "
        "the final return, whatever the drawdowns on the way.",
    )
    try:
        with st.spinner("Loading ETF prices and simulating every strategy..."):
            result = _run(zone, round(tax_pct / 100, 4), round(cost_pct / 100, 5), objective.value)
    except (b.BrownConfigError, MacroDataError, ValueError, *TICKER_ERRORS) as exc:
        st.error(f"Could not run the simulation: {exc}")
        return

    _render_recommendation(result)
    bull = (
        " After 2009 the period is mostly an equity bull market, which flatters the leveraged "
        "Nasdaq-100 sleeve."
        if "NDX2X" in result.cfg.assets
        else " Before each UCITS ETF was listed, its returns come from a proxy (see Assets & "
        "method)."
    )
    st.info(
        f"**In-sample selection.** The winner is picked among {len(result.specs):,} strategies "
        f"on the very period it is evaluated on ({result.dates[0]:%b %Y} – "
        f"{result.dates[-1]:%b %Y}), so its past performance overstates what to expect."
        + bull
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
    _render_gold_rules(result)
    _render_best_by_rule(result)
    st.plotly_chart(brown_plots.plot_quadrant_weights(result), width="stretch")
    counts = b.regime_counts(result.inputs.regimes)
    st.caption("Months per quadrant: " + " · ".join(f"{q}: {n}" for q, n in counts.items()))
    st.plotly_chart(brown_plots.plot_strategy_cloud(result), width="stretch")
    _render_method(result)

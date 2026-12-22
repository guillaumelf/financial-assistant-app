"""Tab 3 — Stock Picking Quality/Value: monthly DCA into quality stocks bought on dips.

Default strategy (no hindsight): the buy candidates are, each day, the top 20 stocks of the
point-in-time S&P 100 by Quality Score (>= 60) computed from the annual reports filed by
then; a line is sold once its Quality Score falls below 60. The user (or the agent, for
the session) can change the universe, the filters and the signal settings, or switch to a
manual pool.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from src.analytics import picking_strategy as ps
from src.analytics import quality_history as qh
from src.analytics import stock_picking as sp
from src.charts import picking_plots
from src.data import index_history, sec_client, universes
from src.data.universes import ScrapeError, normalize_ticker
from src.data.yf_client import TICKER_ERRORS, fetch_trading_history
from src.ui.common import render_skipped

POOL_KEY = "picking_pool"  # manual pool tickers (multiselect)
NAMES_KEY = "picking_pool_names"  # display names of tickers added outside the default pool
# Strategy change requested by the agent: applied before the widgets are rebuilt (a widget's
# key cannot be written once the widget exists in the current run).
PENDING_KEY = "picking_settings_pending"
RESULTS_KEY = "picking_last_results"  # summary of the last backtest, read by the agent
RESET = "__reset__"
K = {  # widget keys
    "mode": "picking_mode",
    "universe": "picking_universe",
    "top_n": "picking_top_n",
    "min_quality_score": "picking_min_score",
    "rsi_threshold": "picking_rsi",
    "channel_years": "picking_channel_years",
    "monthly_contribution": "picking_contribution",
    "max_weight_pct": "picking_max_weight",
}
FILTER_LABELS = {
    "min_roic": ("Min ROIC (%)", "e.g. 15"),
    "min_earnings_growth": ("Min earnings growth (%/yr)", "net income CAGR, ~4 years"),
    "min_operating_margin": ("Min operating margin (%)", ""),
    "min_net_margin": ("Min net margin (%)", ""),
    "min_fcf_margin": ("Min FCF margin (%)", ""),
    "max_net_debt_ebitda": ("Max net debt / EBITDA (x)", "negative = net cash"),
}
VALUATION_LABELS = {
    "max_pe_vs_median": (
        "Max P/E vs 5-year median (x)",
        "e.g. 1.0",
        "Trailing P/E divided by its median of the last 5 years: 1.0 = not above its usual "
        "valuation. Point in time in the backtest (S&P 100 / 500 with SEC EDGAR).",
    ),
    "max_forward_pe": (
        "Max forward P/E",
        "e.g. 25",
        "Price / next-year analyst EPS estimate (Yahoo). Today's recommendations only: "
        "estimates have no history, so the backtest ignores it.",
    ),
    "max_peg": (
        "Max PEG",
        "e.g. 2",
        "P/E / expected earnings growth (Yahoo). Today's recommendations only (no history).",
    ),
}
MODE_LABELS = {
    "quality_top": "Best quality stocks at each date (no hindsight)",
    "manual": "My own selection",
}
FIRST_MONTH = pd.Period("2000-01", freq="M")
CHANNEL_YEARS = (1.0, 2.0, 3.0, 4.0, 5.0)


# ---------------------------------------------------------------------------
# Settings <-> widgets (and the agent's session overrides)
# ---------------------------------------------------------------------------


def _filter_key(name: str) -> str:
    return f"picking_f_{name}"


def _write_widgets(settings: ps.StrategySettings) -> None:
    state = st.session_state
    state[K["mode"]] = settings.mode
    state[K["universe"]] = settings.universe
    state[K["top_n"]] = settings.rule.top_n
    state[K["min_quality_score"]] = int(settings.rule.min_quality_score)
    state[K["rsi_threshold"]] = int(settings.rsi_threshold)
    state[K["channel_years"]] = float(settings.channel_years)
    state[K["monthly_contribution"]] = int(settings.monthly_contribution)
    state[K["max_weight_pct"]] = int(settings.max_weight_pct)
    for name in ps.FILTER_KEYS:
        state[_filter_key(name)] = getattr(settings.rule, name)
    state.setdefault(NAMES_KEY, {}).update(settings.pool)
    state[POOL_KEY] = list(settings.pool)


def current_settings() -> ps.StrategySettings:
    """The strategy currently set in the tab (default before the tab is opened)."""
    cfg = sp.load_config()
    default = ps.StrategySettings.default(cfg)
    state = st.session_state
    if K["mode"] not in state:
        return default
    names: dict[str, str] = state.get(NAMES_KEY, {})
    pool = (
        tuple((t, names.get(t) or cfg.default_pool.get(t, t)) for t in state.get(POOL_KEY) or [])
        or default.manual_pool
    )
    try:
        return replace(
            default,
            mode=state[K["mode"]],
            universe=state.get(K["universe"], default.universe),
            rule=qh.QualityRule(
                top_n=int(state.get(K["top_n"], default.rule.top_n)),
                min_quality_score=float(
                    state.get(K["min_quality_score"], default.rule.min_quality_score)
                ),
                **{
                    name: (
                        None
                        if state.get(_filter_key(name)) is None
                        else float(state[_filter_key(name)])
                    )
                    for name in ps.FILTER_KEYS
                },
            ),
            rsi_threshold=float(state.get(K["rsi_threshold"], default.rsi_threshold)),
            channel_years=float(state.get(K["channel_years"], default.channel_years)),
            monthly_contribution=float(
                state.get(K["monthly_contribution"], default.monthly_contribution)
            ),
            max_weight_pct=float(state.get(K["max_weight_pct"], default.max_weight_pct)),
            manual_pool=pool,
        ).validated()
    except ps.StrategySettingsError:
        return default


def request_settings_change(settings: ps.StrategySettings | None) -> None:
    """Ask the tab to switch to ``settings`` (``None`` = default strategy) on the next run."""
    st.session_state[PENDING_KEY] = RESET if settings is None else settings


def _apply_pending(cfg: sp.PickingConfig) -> None:
    pending = st.session_state.pop(PENDING_KEY, None)
    if pending is None:
        if K["mode"] not in st.session_state:
            _write_widgets(ps.StrategySettings.default(cfg))
        return
    _write_widgets(ps.StrategySettings.default(cfg) if pending == RESET else pending)


def _restore_defaults() -> None:
    _write_widgets(ps.StrategySettings.default(sp.load_config()))


# ---------------------------------------------------------------------------
# Cached data and simulation
# ---------------------------------------------------------------------------


def _universe_members(universe: str) -> dict[str, str]:
    """Today's members (used without EDGAR, or for the Euro Stoxx 50)."""
    if universe == "eurostoxx50":
        return universes.get_universe(universes.UniverseName.EUROSTOXX50).tickers
    if universe == "sp100":
        return universes.get_universe(universes.UniverseName.SP100).tickers
    membership = index_history.sp500_membership()
    names = dict(zip(membership.intervals["ticker"], membership.intervals["name"], strict=True))
    return {t: names.get(t, t) for t in membership.members(pd.Timestamp.today())}


@st.cache_data(ttl=86400, show_spinner=False)
def _plan(
    universe: str, pool: tuple[tuple[str, str], ...], edgar: bool, mode: str
) -> ps.QualityPlan:
    cfg = sp.load_config()
    if mode == "manual":
        return ps.static_plan(dict(pool), cfg, use_edgar=edgar)
    if edgar and universe in ps.POINT_IN_TIME:
        return ps.point_in_time_plan(universe, cfg)
    plan = ps.static_plan(_universe_members(universe), cfg, use_edgar=False)
    plan.warnings.append(
        "Today's members are used for the whole period (survivorship bias) and Yahoo Finance "
        "keeps ~4 years of statements: the backtest window is short."
        + ("" if universe == "eurostoxx50" else " Set SEC_USER_AGENT to rebuild the past index.")
    )
    return plan


def _plan_for(settings: ps.StrategySettings, edgar: bool) -> ps.QualityPlan:
    pool = settings.manual_pool if settings.mode == "manual" else ()
    return _plan(settings.universe, pool, edgar, settings.mode)


@st.cache_data(ttl=3600, show_spinner=False)
def _calendar() -> pd.DatetimeIndex:
    return fetch_trading_history(sp.load_config().benchmark)["Adj Close"].dropna().index


@st.cache_data(ttl=86400, show_spinner=False)
def _signals(
    settings: ps.StrategySettings, edgar: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    plan = _plan_for(settings, edgar)
    calendar = _calendar()
    buy, sell = ps.signals_for(plan, settings, calendar)
    first = (
        plan.coverage_start(calendar, sp.load_config().min_score_coverage)
        if settings.mode == "quality_top"
        else calendar[0]
    )
    return buy, sell, first


@st.cache_data(ttl=3600, show_spinner=False)
def _load(pool: tuple[tuple[str, str], ...]) -> tuple[sp.PickingMarket, dict[str, str]]:
    return sp.load_market(sp.load_config(), dict(pool))


def _tradable(settings: ps.StrategySettings, edgar: bool) -> tuple[tuple[str, str], ...]:
    """Stocks the strategy may ever buy (their prices are needed)."""
    plan = _plan_for(settings, edgar)
    if settings.mode == "manual":
        return settings.manual_pool
    buy, _, first = _signals(settings, edgar)
    ever = [t for t in buy.columns if buy.loc[first:, t].any()]
    return tuple((t, plan.names.get(t, t)) for t in ever)


@st.cache_data(ttl=3600, show_spinner=False)
def _run(
    settings: ps.StrategySettings,
    edgar: bool,
    start: pd.Timestamp,
    end: pd.Timestamp,
    tax_rate: float,
) -> sp.PickingResult:
    cfg = settings.apply(sp.load_config())
    market, _ = _load(_tradable(settings, edgar))
    buy, sell, _ = _signals(settings, edgar)
    return sp.simulate(market, cfg, start, end, tax_rate=tax_rate, buyable=buy, sell=sell)


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


def _pool_selector(cfg: sp.PickingConfig) -> None:
    """Multiselect of the manual pool (type a Yahoo ticker to add one)."""
    names: dict[str, str] = st.session_state.setdefault(NAMES_KEY, {})
    options = list(dict.fromkeys([*cfg.default_pool, *st.session_state.get(POOL_KEY, [])]))
    selected = st.multiselect(
        "My stocks",
        options=options,
        key=POOL_KEY,
        accept_new_options=True,
        format_func=lambda tk: (
            f"{tk} · {names.get(tk) or cfg.default_pool.get(tk, tk)}"
            if (names.get(tk) or cfg.default_pool.get(tk))
            else tk
        ),
        help="Remove a stock with its ✕, add one by typing its Yahoo Finance ticker "
        "(e.g. ASML.AS, COST) and pressing Enter.",
    )
    clean = []
    for raw in selected:
        try:
            clean.append(normalize_ticker(raw))
        except ValueError:
            st.warning(f"Ignored invalid ticker {raw!r}.")
    if clean != selected:
        st.session_state[POOL_KEY] = clean


def _strategy_controls(cfg: sp.PickingConfig) -> None:
    st.radio(
        "Stock selection",
        options=list(MODE_LABELS),
        format_func=MODE_LABELS.get,
        horizontal=True,
        key=K["mode"],
        help="You can also ask the AI agent to change the strategy for this session, e.g. "
        "'top 10 stocks with ROIC > 15% and earnings growth > 12%/year'.",
    )
    manual = st.session_state[K["mode"]] == "manual"
    c1, c2, c3 = st.columns(3)
    if manual:
        with c1:
            _pool_selector(cfg)
    else:
        c1.selectbox(
            "Universe",
            options=list(ps.UNIVERSES),
            format_func=ps.UNIVERSES.get,
            key=K["universe"],
            help="S&P 100 = the 100 largest S&P 500 members at each past month-end (rebuilt "
            "from the index history). Euro Stoxx 50: today's members, Yahoo data only.",
        )
        c2.number_input("Buy candidates (top N by Quality Score)", 1, 50, step=1, key=K["top_n"])
    c3.slider(
        "Min Quality Score (to buy and to keep)",
        0,
        100,
        step=5,
        key=K["min_quality_score"],
        help="A held stock is sold in full when its Quality Score, recomputed at each annual "
        "report, falls below this threshold.",
    )
    if not manual:
        with st.expander("Entry filters (optional)"):
            cols = st.columns(3)
            for i, (name, (label, hint)) in enumerate(FILTER_LABELS.items()):
                cols[i % 3].number_input(
                    label, value=None, step=1.0, key=_filter_key(name), placeholder=hint or "none"
                )
    with st.expander("Valuation filters (optional)"):
        cols = st.columns(3)
        for i, (name, (label, hint, help_)) in enumerate(VALUATION_LABELS.items()):
            cols[i].number_input(
                label,
                value=None,
                min_value=0.01,
                step=0.1,
                key=_filter_key(name),
                placeholder=hint,
                help=help_,
            )
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.number_input(
        "RSI turn-up level",
        5,
        50,
        step=1,
        key=K["rsi_threshold"],
        help="A stock in the buy zone is bought once its RSI (14d) crosses back above this.",
    )
    d2.select_slider(
        "Regression channel",
        options=list(CHANNEL_YEARS),
        format_func=lambda y: f"{y:g} years",
        key=K["channel_years"],
    )
    d3.number_input("Monthly deposit ($)", 100, 100_000, step=100, key=K["monthly_contribution"])
    d4.number_input(
        "Max weight per stock (%)",
        5,
        100,
        step=5,
        key=K["max_weight_pct"],
        help=f"Once the portfolio holds {cfg.cap_from_lines} stocks, a buy never takes a line "
        "above this share of the portfolio (no cap before, while it is being built); the cash "
        "that cannot be placed waits for the next signal (earning T-bills). A line that grows "
        "above it by its own rise is kept, not reinforced.",
    )
    d5.slider(
        "French flat tax (PFU)",
        0.0,
        40.0,
        round(cfg.tax_rate * 100, 1),
        step=0.1,
        format="%.1f%%",
        key="picking_tax",
        help="On dividends, cash interest and realised gains when paid; unrealised gains are "
        "taxed as if everything were sold at the end (net of carried-forward losses).",
    )
    st.button("Restore default strategy", key="picking_reset", on_click=_restore_defaults)


def _period_selector(
    settings: ps.StrategySettings, first: pd.Timestamp, last: pd.Timestamp, cfg: sp.PickingConfig
) -> tuple[pd.Timestamp, pd.Timestamp]:
    lo = max(FIRST_MONTH, first.to_period("M"))
    months = pd.period_range(lo, last.to_period("M"), freq="M")
    if settings.mode == "manual":
        start = max(months[0], (last - pd.DateOffset(years=cfg.default_years)).to_period("M"))
        help_text = "Deposits start in the first month (default: last 10 years)."
    else:
        start = months[0]
        help_text = (
            "Starts when enough annual reports are on file to score most of the universe; "
            "by default the longest possible period."
        )
    key = f"picking_period_{settings.mode}_{settings.universe}_{lo}"
    start, end = st.select_slider(
        "Simulation period",
        options=list(months),
        value=(start, months[-1]),
        format_func=lambda p: p.strftime("%b %Y"),
        key=key,
        help=help_text,
    )
    return start.to_timestamp(how="start"), min(end.to_timestamp(how="end"), last)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


METRIC_COLUMNS = {
    "final_value_usd": st.column_config.NumberColumn("Value if sold", format="dollar"),
    "invested_usd": st.column_config.NumberColumn("Deposited", format="dollar"),
    "gain_before_tax_usd": st.column_config.NumberColumn(
        "Gain before tax",
        format="dollar",
        help="Value before the flat tax on unrealised gains, minus the deposits.",
    ),
    "gain_usd": st.column_config.NumberColumn(
        "Gain after tax",
        format="dollar",
        help="Value if sold (after the flat tax on the unrealised gain) minus the deposits.",
    ),
    "xirr_pct": st.column_config.NumberColumn(
        "Annual return (XIRR)",
        format="%.1f%%",
        help="Money-weighted annual return of the monthly deposits, after fees and taxes.",
    ),
    "max_drawdown_pct": st.column_config.NumberColumn(
        "Max drawdown",
        format="%.1f%%",
        help="Worst fall of the time-weighted return (deposits removed).",
    ),
    "cash_usd": st.column_config.NumberColumn("Cash waiting", format="dollar"),
    "buys": st.column_config.NumberColumn("Buys", format="%d"),
    "sells": st.column_config.NumberColumn(
        "Sells",
        format="%d",
        help="Lines sold because their Quality Score fell below the threshold.",
    ),
    "fees_usd": st.column_config.NumberColumn("IBKR fees paid", format="dollar"),
    "taxes_paid_usd": st.column_config.NumberColumn(
        "Taxes paid",
        format="dollar",
        help="Flat tax on dividends, on the interest of the cash waiting for a signal and on "
        "the gains realised by sales.",
    ),
    "tax_if_sold_usd": st.column_config.NumberColumn(
        "Tax if sold today",
        format="dollar",
        help="Flat tax on the unrealised gains, already deducted from the value.",
    ),
}


def _render_kpis(result: sp.PickingResult) -> None:
    metrics = result.metrics()
    passive = metrics.loc[sp.PASSIVE_LABEL]
    cols = st.columns(len(metrics))
    for col, (label, row) in zip(cols, metrics.iterrows(), strict=True):
        delta = None
        if label != sp.PASSIVE_LABEL:
            delta = f"{row['final_value_usd'] - passive['final_value_usd']:+,.0f} $ vs S&P 500 DCA"
        col.metric(label, f"${row['final_value_usd']:,.0f}", delta)
        col.caption(
            f"Annual return **{row['xirr_pct']:.1f}%** · max drawdown "
            f"{row['max_drawdown_pct']:.1f}%"
        )


def _render_composition(result: sp.PickingResult, names: dict[str, str]) -> None:
    st.markdown("**Final portfolios** (market value before tax)")
    colors = picking_plots.holding_colors(result, list(names))
    cols = st.columns(len(result.cfg.strategies))
    for col, s in zip(cols, result.cfg.strategies, strict=True):
        col.plotly_chart(
            picking_plots.plot_composition(result, s.key, colors, names),
            width="stretch",
            key=f"picking_donut_{s.key}",
        )
    table = pd.DataFrame(
        {s.label: result.composition(s.key) for s in result.cfg.strategies}
    ).fillna(0.0)
    shares = table / table.sum() * 100
    detail = pd.concat({"Value ($)": table, "Weight (%)": shares}, axis=1)
    detail.index = [f"{tk} · {names[tk]}" if tk in names else tk for tk in detail.index]
    with st.expander("Composition details"):
        st.dataframe(detail.style.format("{:,.0f}"), width="stretch")


def _render_trades(result: sp.PickingResult, names: dict[str, str]) -> None:
    frames = []
    for s in result.cfg.strategies:
        trades = result.strategies[s.key].trades
        if len(trades):
            frames.append(trades.assign(strategy=s.label))
    with st.expander("Trade log"):
        if not frames:
            st.info("No trade in this period.")
            return
        log = pd.concat(frames).sort_values("date", ascending=False)
        log["company"] = log["ticker"].map(names)
        st.dataframe(
            log[
                [
                    "date",
                    "strategy",
                    "side",
                    "ticker",
                    "company",
                    "amount_usd",
                    "price_usd",
                    "fee_usd",
                    "gain_usd",
                    "tax_usd",
                    "reason",
                ]
            ],
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "side": st.column_config.TextColumn("Side"),
                "amount_usd": st.column_config.NumberColumn(
                    "Amount", format="dollar", help="Buy: cash spent. Sell: proceeds after fees."
                ),
                "price_usd": st.column_config.NumberColumn("Price", format="dollar"),
                "fee_usd": st.column_config.NumberColumn("IBKR fee", format="$%.2f"),
                "gain_usd": st.column_config.NumberColumn("Realised gain", format="dollar"),
                "tax_usd": st.column_config.NumberColumn("Flat tax", format="dollar"),
                "reason": st.column_config.TextColumn("Why sold"),
            },
            hide_index=True,
            width="stretch",
        )


@st.cache_data(ttl=3600, show_spinner=False)
def _today_status(pool: tuple[tuple[str, str], ...], cfg: sp.PickingConfig) -> pd.DataFrame:
    market, _ = sp.load_market(cfg, dict(pool))
    return sp.current_status(market, cfg)


@st.cache_data(ttl=3600, show_spinner=False)
def _valuation(settings: ps.StrategySettings, edgar: bool, tickers: tuple[str, ...]):
    return ps.valuation_today(_plan_for(settings, edgar), list(tickers))


REC_COLUMNS = {
    "name": st.column_config.TextColumn("Company"),
    "recommendation": st.column_config.TextColumn(
        "Recommendation",
        help="🟢 at or below a lower band of the regression channel and the RSI is back above "
        "the threshold · 🟠 below a band but the RSI is still low (falling knife: wait) · ⚪ "
        "above the band · 🔴 a valuation filter is exceeded · ⚫ a valuation filter is set but "
        "the figure is unknown",
    ),
    "channel_z": st.column_config.NumberColumn(
        "Channel position", format="%+.2f std", help="(close - trend) / residual std"
    ),
    "rsi": st.column_config.NumberColumn("RSI 14d", format="%.0f"),
    "pe": st.column_config.NumberColumn("P/E", format="%.1f"),
    "pe_vs_median": st.column_config.NumberColumn(
        "P/E vs 5y median", format="%.2fx", help="Trailing P/E / its median of the last 5 years"
    ),
    "forward_pe": st.column_config.NumberColumn("Forward P/E", format="%.1f"),
    "peg": st.column_config.NumberColumn("PEG", format="%.2f"),
    "quality_score": st.column_config.NumberColumn("Quality Score", format="%.0f"),
    "roic_pct": st.column_config.NumberColumn("ROIC", format="%.1f%%"),
    "earnings_growth_pct": st.column_config.NumberColumn("Earnings growth", format="%.1f%%/yr"),
    "operating_margin_pct": st.column_config.NumberColumn("Op. margin", format="%.1f%%"),
    "fcf_margin_pct": st.column_config.NumberColumn("FCF margin", format="%.1f%%"),
    "net_debt_to_ebitda": st.column_config.NumberColumn("Net debt/EBITDA", format="%.1fx"),
    "fiscal_year_end": st.column_config.DateColumn("Fiscal year", format="YYYY-MM"),
}


def _render_today(
    settings: ps.StrategySettings, plan: ps.QualityPlan, edgar: bool, cfg: sp.PickingConfig
) -> None:
    day = _calendar()[-1]
    run_cfg = settings.apply(cfg)
    table = ps.candidates_today(plan, settings, day)
    valuation = None
    if ps.has_valuation_filter(settings.rule) and not table.empty:
        # The valuation filters come before the top N: value every quality-admitted stock.
        quality_ok = [
            t
            for t, ok in zip(
                table.index,
                [settings.rule.admits(m) for m in table.to_dict(orient="records")],
                strict=True,
            )
            if ok
        ]
        with st.spinner("Valuing the quality stocks..."):
            valuation = _valuation(settings, edgar, tuple(quality_ok))
        table = ps.candidates_today(plan, settings, day, valuation)
    if settings.mode == "quality_top":
        st.markdown(
            f"**Recommendations today** — the top {settings.rule.top_n} "
            f"{ps.UNIVERSES[settings.universe]} stocks by Quality Score (latest annual reports), "
            "with where each stands in its regression channel and its valuation"
        )
        table = table[table["candidate"]] if not table.empty else table
    else:
        st.markdown("**Recommendations today** — my stocks, channel position and valuation")
    if table.empty:
        st.info("No stock passes the quality criteria today.")
        return
    tickers = tuple(table.index)
    with st.spinner("Today's prices and valuations..."):
        status = _today_status(tuple((t, plan.names.get(t, t)) for t in tickers), run_cfg)
        if valuation is None:
            valuation = _valuation(settings, edgar, tickers)
    table = table.join(status[["channel_z", "rsi"]], how="left").join(
        valuation.reindex(tickers), how="left"
    )
    bands = [s.std for s in run_cfg.strategies]
    table["recommendation"] = [
        ps.recommendation(row, settings.rule, bands, settings.rsi_threshold)
        for row in table.to_dict(orient="records")
    ]
    table["_rank"] = table["recommendation"].map(ps.recommendation_rank)
    table = table.sort_values(["_rank", "channel_z"]).drop(columns="_rank")
    st.dataframe(
        table[[c for c in REC_COLUMNS if c in table.columns]],
        column_config=REC_COLUMNS,
        width="stretch",
    )
    st.caption(
        "Filters (quality, entry and valuation) are applied before ranking the top "
        f"{settings.rule.top_n}. "
        "🟢 = the stock meets every criterion today: quality, valuation filters, price at or "
        f"below a lower band of its {settings.channel_years:g}-year regression channel and RSI "
        f"back above {settings.rsi_threshold:g} (🟠 = still falling, wait). P/E vs 5y median: "
        + (
            "market cap / latest annual net income (SEC filings), as in the backtest. "
            if plan.pe_ratio is not None
            else "Yahoo price / trailing EPS vs its median over Yahoo's ~4 years. "
        )
        + "Forward P/E and PEG: Yahoo analyst estimates. Annual figures only (the Quality "
        "Screener tab uses trailing-twelve-month margins, so scores can differ a little)."
    )


def _render_method(cfg: sp.PickingConfig, settings: ps.StrategySettings, source: str) -> None:
    with st.expander("Method & fees"):
        usd, eur = cfg.fees["USD"], cfg.fees["EUR"]
        st.caption(
            "**Selection without hindsight.** Each annual report is used from the day after it "
            f"was filed ({source}); the Quality Score is the screener's formula on the annual "
            "statements (ROIC, FCF margin, operating margin, net debt / EBITDA). The S&P 100 of "
            "a past month is the 100 largest members of the S&P 500 of that time (membership "
            "rebuilt from Wikipedia's list of index changes; market cap = Yahoo month-end close "
            "x diluted share count from SEC filings), applied the following month. "
            "**Signals** use adjusted closes and a linear regression on the trailing "
            f"{settings.channel_years:g} years of trading days, recomputed every day with past "
            f"prices only; RSI {cfg.rsi_window}d with simple means. **Orders**: fractional "
            "shares at the next close, split-adjusted prices in USD. A sale sells the whole line; "
            "the flat tax applies to the realised gain net of carried-forward losses. **Fees**: "
            f"Interactive Brokers Pro *Tiered* — US stocks ${usd.tiers[0][1]} per share up to "
            f"{usd.tiers[0][0]:,.0f} shares a month, degressive above, min "
            f"${usd.min_per_order:.2f}, max {usd.max_pct_of_value:.0%} of the order, plus "
            f"~${usd.third_party_per_share} per share of exchange/clearing fees; EUR stocks "
            f"{eur.tiers[0][1]:.2%} of the order, min €{eur.min_per_order:.2f}; FX conversion "
            f"min ${cfg.fx_fee.min_usd:.0f}. Dividends are paid in cash on the ex-date, net of "
            f"the flat tax. Idle cash earns the {cfg.cash_proxy} return, taxed. Benchmark: "
            f"{cfg.benchmark} (total return)."
        )


def render() -> None:
    cfg = sp.load_config()
    _apply_pending(cfg)
    _strategy_controls(cfg)
    settings = current_settings()
    st.info(f"**Strategy:** {settings.summary()}", icon="💎")

    edgar = sec_client.is_configured()
    first_load = (
        "Loading the point-in-time universe: index history, share counts and ~15 years of SEC "
        "filings. The first load takes a few minutes (cached on disk afterwards)..."
        if edgar and settings.mode == "quality_top" and settings.universe in ps.POINT_IN_TIME
        else "Loading annual reports and prices..."
    )
    try:
        with st.spinner(first_load):
            plan = _plan_for(settings, edgar)
            _, _, first = _signals(settings, edgar)
            market, failures = _load(_tradable(settings, edgar))
    except (ValueError, ScrapeError, sec_client.SecError, *TICKER_ERRORS) as exc:
        st.error(f"Could not load the data: {exc}")
        return
    render_skipped({**failures, **plan.failures}, {})
    if not edgar and settings.mode == "quality_top" and settings.universe in ps.POINT_IN_TIME:
        st.warning(
            "**SEC_USER_AGENT is not set**: the past S&P 100 cannot be rebuilt and Yahoo "
            "Finance only keeps ~4 years of annual reports. See the README to enable SEC EDGAR.",
            icon="⚠️",
        )
    for note in plan.warnings:
        st.caption(f"ℹ️ {note}")
    if note := ps.backtest_valuation_note(plan, settings):
        st.caption(f"ℹ️ {note}")

    start, end = _period_selector(settings, first, market.benchmark.index[-1], cfg)
    tax = round(float(st.session_state.get("picking_tax", cfg.tax_rate * 100)) / 100, 4)
    try:
        with st.spinner("Simulating..."):
            result = _run(settings, edgar, start, end, tax)
    except ValueError as exc:
        st.error(f"Could not run the simulation: {exc}")
        return

    if settings.mode == "manual":
        st.warning(
            "**Hindsight bias.** Your selection is made today, knowing which companies became "
            "winners: the further back the simulation starts, the more it flatters stock picking.",
            icon="⚠️",
        )
    metrics = result.metrics()
    st.session_state[RESULTS_KEY] = {
        "period": f"{result.start.date()} to {result.end.date()}",
        "fundamentals_source": plan.source,
        "results": metrics[
            ["final_value_usd", "invested_usd", "xirr_pct", "max_drawdown_pct", "buys", "sells"]
        ]
        .round(1)
        .to_dict(orient="index"),
    }
    _render_kpis(result)
    st.dataframe(metrics, column_config=METRIC_COLUMNS, width="stretch")
    st.plotly_chart(picking_plots.plot_value_drawdown(result), width="stretch")
    names = {**plan.names, **market.names}
    _render_composition(result, names)
    _render_trades(result, names)
    _render_today(settings, plan, edgar, cfg)
    _render_method(settings.apply(cfg), settings, plan.source)

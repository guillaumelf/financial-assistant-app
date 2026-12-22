"""Tab 3 — Stock Picking Quality/Value: monthly DCA into quality stocks bought on dips."""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from src.analytics import stock_picking as sp
from src.charts import picking_plots
from src.data.universes import normalize_ticker
from src.data.yf_client import TICKER_ERRORS
from src.ui.common import render_skipped

POOL_KEY = "picking_pool"  # selected tickers (the agent may override it, phase 3)
NAMES_KEY = "picking_pool_names"  # display names of tickers added outside the default pool
# Pool change requested by the agent: applied before the selector widget is rebuilt (a
# widget's key cannot be written once the widget exists in the current run).
PENDING_KEY = "picking_pool_pending"
RESET = "__reset__"


def current_pool() -> dict[str, str]:
    """The pool currently selected in the tab (default pool before the tab is opened)."""
    cfg = sp.load_config()
    names: dict[str, str] = st.session_state.get(NAMES_KEY, {})
    tickers = st.session_state.get(POOL_KEY) or list(cfg.default_pool)
    return {t: names.get(t) or cfg.default_pool.get(t, t) for t in tickers}


def request_pool_change(override: dict[str, str] | None) -> None:
    """Ask the tab to switch to ``override`` (``None`` = default pool) on the next run."""
    st.session_state[PENDING_KEY] = RESET if override is None else dict(override)


def _apply_pending(cfg: sp.PickingConfig) -> None:
    pending = st.session_state.pop(PENDING_KEY, None)
    if pending is None:
        return
    if pending == RESET:
        st.session_state[POOL_KEY] = list(cfg.default_pool)
        return
    st.session_state.setdefault(NAMES_KEY, {}).update(pending)
    st.session_state[POOL_KEY] = list(pending)


FIRST_MONTH = pd.Period("2000-01", freq="M")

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
    "fees_usd": st.column_config.NumberColumn("IBKR fees paid", format="dollar"),
    "taxes_paid_usd": st.column_config.NumberColumn(
        "Taxes paid",
        format="dollar",
        help="Flat tax on dividends and on the interest of the cash waiting for a signal.",
    ),
    "tax_if_sold_usd": st.column_config.NumberColumn(
        "Tax if sold today",
        format="dollar",
        help="Flat tax on the unrealised gains, already deducted from the value.",
    ),
}


@st.cache_data(ttl=3600, show_spinner=False)
def _load(pool: tuple[tuple[str, str], ...]) -> tuple[sp.PickingMarket, dict[str, str]]:
    return sp.load_market(sp.load_config(), dict(pool))


@st.cache_data(ttl=3600, show_spinner=False)
def _run(
    pool: tuple[tuple[str, str], ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    tax_rate: float,
    contribution: float,
) -> sp.PickingResult:
    cfg = dataclasses.replace(sp.load_config(), monthly_contribution=contribution)
    market, _ = _load(pool)
    return sp.simulate(market, cfg, start, end, tax_rate=tax_rate)


@st.cache_data(ttl=3600, show_spinner=False)
def _status(pool: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    market, _ = _load(pool)
    return sp.current_status(market, sp.load_config())


def _pool_selector(cfg: sp.PickingConfig) -> dict[str, str]:
    """Multiselect of the quality pool (type a Yahoo ticker to add one)."""
    _apply_pending(cfg)
    names: dict[str, str] = st.session_state.setdefault(NAMES_KEY, {})
    if POOL_KEY not in st.session_state:
        st.session_state[POOL_KEY] = list(cfg.default_pool)
    options = list(dict.fromkeys([*cfg.default_pool, *st.session_state[POOL_KEY]]))
    selected = st.multiselect(
        "Quality pool",
        options=options,
        key=POOL_KEY,
        accept_new_options=True,
        format_func=lambda tk: (
            f"{tk} · {names.get(tk) or cfg.default_pool.get(tk, tk)}"
            if (names.get(tk) or cfg.default_pool.get(tk))
            else tk
        ),
        help="Remove a stock with its ✕, add one by typing its Yahoo Finance ticker "
        "(e.g. ASML.AS, COST) and pressing Enter. You can also ask the agent to pick the pool, "
        "for instance by criteria.",
    )
    pool: dict[str, str] = {}
    for raw in selected:
        try:
            ticker = normalize_ticker(raw)
        except ValueError:
            st.warning(f"Ignored invalid ticker {raw!r}.")
            continue
        pool[ticker] = names.get(ticker) or cfg.default_pool.get(ticker, ticker)
    st.button(
        "Reset to the default pool",
        key="picking_reset",
        on_click=_reset_pool,  # callbacks run before the widgets are rebuilt
        args=(list(cfg.default_pool),),
    )
    return pool


def _reset_pool(default: list[str]) -> None:
    st.session_state[POOL_KEY] = default


def _period_selector(
    cfg: sp.PickingConfig, last: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp]:
    months = pd.period_range(FIRST_MONTH, last.to_period("M"), freq="M")
    default_start = max(months[0], (last - pd.DateOffset(years=cfg.default_years)).to_period("M"))
    start, end = st.select_slider(
        "Simulation period",
        options=list(months),
        value=(default_start, months[-1]),
        format_func=lambda p: p.strftime("%b %Y"),
        key="picking_period",
        help="Deposits start in the first month. A stock is only bought once it has 3 years "
        "of history (its regression channel needs them).",
    )
    return start.to_timestamp(how="start"), min(end.to_timestamp(how="end"), last)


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


def _render_status(status: pd.DataFrame, cfg: sp.PickingConfig) -> None:
    st.markdown("**Signals today** — where each stock stands in its 3-year channel")
    table = status.copy()
    table["zone"] = pd.cut(
        table["channel_z"],
        bins=[-float("inf"), -2, -1, float("inf")],
        labels=["Below -2 std", "Below -1 std", "Above -1 std"],
        right=True,
    ).astype(str)
    columns = {
        "name": st.column_config.TextColumn("Company"),
        "channel_z": st.column_config.NumberColumn(
            "Channel position", format="%+.2f std", help="(close - trend) / residual std"
        ),
        "zone": st.column_config.TextColumn("Zone"),
        "rsi": st.column_config.NumberColumn("RSI 14d", format="%.0f"),
    }
    for s in cfg.strategies:
        columns[f"signal_{s.key}"] = st.column_config.CheckboxColumn(f"Buy now ({s.label})")
        columns[f"last_{s.key}"] = st.column_config.DateColumn(
            f"Last signal ({s.label})", format="YYYY-MM-DD"
        )
    st.dataframe(
        table.sort_values("channel_z")[list(columns)],
        column_config=columns,
        width="stretch",
    )
    st.caption(
        f"A buy fires when the close is at or below the band **and** the RSI crosses back above "
        f"{cfg.rsi_threshold:.0f}; it is executed at the next close."
    )


def _render_composition(result: sp.PickingResult, pool: dict[str, str]) -> None:
    st.markdown("**Final portfolios** (market value before tax)")
    colors = picking_plots.holding_colors(result, list(pool))
    cols = st.columns(len(result.cfg.strategies))
    for col, s in zip(cols, result.cfg.strategies, strict=True):
        col.plotly_chart(
            picking_plots.plot_composition(result, s.key, colors, pool),
            width="stretch",
            key=f"picking_donut_{s.key}",
        )
    table = pd.DataFrame(
        {s.label: result.composition(s.key) for s in result.cfg.strategies}
    ).fillna(0.0)
    shares = table / table.sum() * 100
    detail = pd.concat({"Value ($)": table, "Weight (%)": shares}, axis=1)
    detail.index = [f"{tk} · {pool[tk]}" if tk in pool else tk for tk in detail.index]
    with st.expander("Composition details"):
        st.dataframe(detail.style.format("{:,.0f}"), width="stretch")


def _render_trades(result: sp.PickingResult, pool: dict[str, str]) -> None:
    frames = []
    for s in result.cfg.strategies:
        trades = result.strategies[s.key].trades
        if len(trades):
            frames.append(trades.assign(strategy=s.label))
    with st.expander("Buy log"):
        if not frames:
            st.info("No buy signal in this period.")
            return
        log = pd.concat(frames).sort_values("date", ascending=False)
        log["company"] = log["ticker"].map(pool)
        st.dataframe(
            log[["date", "strategy", "ticker", "company", "amount_usd", "price_usd", "fee_usd"]],
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "amount_usd": st.column_config.NumberColumn("Amount", format="dollar"),
                "price_usd": st.column_config.NumberColumn("Price", format="dollar"),
                "fee_usd": st.column_config.NumberColumn("IBKR fee", format="$%.2f"),
            },
            hide_index=True,
            width="stretch",
        )


def render() -> None:
    cfg = sp.load_config()
    st.markdown(
        f"Every month **${cfg.monthly_contribution:,.0f}** (adjustable) is invested. The passive "
        "investor buys the **S&P 500**. The stock picker only buys **quality stocks on a dip**: "
        "a stock at or below the lower band of its 3-year regression channel (-1 std or -2 std), "
        f"once its RSI turns back above {cfg.rsi_threshold:.0f} — no falling knives. Until then "
        "the cash waits (earning T-bill interest). Each buy spends all the cash, aiming at equal "
        "weights without any cap, and nothing is ever sold."
    )
    pool = _pool_selector(cfg)
    if not pool:
        st.info("Add at least one stock to the quality pool.")
        return
    pool_key = tuple(pool.items())
    try:
        with st.spinner("Loading prices and dividends from Yahoo Finance..."):
            market, failures = _load(pool_key)
    except (ValueError, *TICKER_ERRORS) as exc:
        st.error(f"Could not load the quality pool: {exc}")
        return
    render_skipped(failures, {})

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        start, end = _period_selector(cfg, market.benchmark.index[-1])
    tax_pct = c2.slider(
        "French flat tax (PFU)",
        0.0,
        40.0,
        round(cfg.tax_rate * 100, 1),
        step=0.1,
        format="%.1f%%",
        key="picking_tax",
        help="Taxes dividends and cash interest when paid; unrealised gains are taxed as if "
        "everything were sold at the end (the S&P 500 ETF is treated as accumulating).",
    )
    contribution = c3.number_input(
        "Monthly deposit ($)",
        min_value=100,
        max_value=100_000,
        value=int(cfg.monthly_contribution),
        step=100,
        key="picking_contribution",
    )
    try:
        with st.spinner("Simulating..."):
            result = _run(pool_key, start, end, round(tax_pct / 100, 4), float(contribution))
    except ValueError as exc:
        st.error(f"Could not run the simulation: {exc}")
        return

    st.warning(
        "**Hindsight bias.** The pool is chosen today, among the winners of the last decade: "
        "the further back the simulation starts, the more it flatters stock picking (survivors "
        "only, and the quality criteria use today's figures).",
        icon="⚠️",
    )
    _render_kpis(result)
    st.dataframe(result.metrics(), column_config=METRIC_COLUMNS, width="stretch")
    st.plotly_chart(picking_plots.plot_value_drawdown(result), width="stretch")
    _render_composition(result, pool)
    _render_trades(result, pool)
    _render_status(_status(pool_key), cfg)

    with st.expander("Method & fees"):
        usd, eur = cfg.fees["USD"], cfg.fees["EUR"]
        st.caption(
            f"Signals use adjusted closes and a linear regression on the trailing "
            f"{cfg.channel_days} trading days (~3 years), recomputed every day with past prices "
            f"only; RSI {cfg.rsi_window}d with simple means (as in the Valuation & Timing tab). "
            "Orders: fractional shares at the next close, split-adjusted prices in USD (FX "
            "converted for non-USD stocks). Fees: Interactive Brokers Pro *Tiered* — US stocks "
            f"${usd.tiers[0][1]} per share up to {usd.tiers[0][0]:,.0f} shares a month, "
            f"degressive above, min ${usd.min_per_order:.2f}, max {usd.max_pct_of_value:.0%} of "
            f"the order, plus ~${usd.third_party_per_share} per share of exchange/clearing fees; "
            f"EUR stocks {eur.tiers[0][1]:.2%} of the order, min €{eur.min_per_order:.2f}; FX "
            f"conversion min ${cfg.fx_fee.min_usd:.0f}. Dividends are paid in cash on the "
            "ex-date, net of the flat tax, and reinvested at the next signal. Idle cash earns "
            f"the {cfg.cash_proxy} return, taxed. Benchmark: {cfg.benchmark} (total return)."
        )

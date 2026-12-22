"""Python tools exposed to the Ollama agent (native tools + MCP passthrough).

Every handler returns a JSON-friendly ``dict``; :func:`to_jsonable` rounds floats and turns
NaN into ``null`` so small models are not fed noise. Handler errors are returned as
``{"error": ...}`` rather than raised, so the model can recover or explain the failure.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.agent import picking_tools as pk
from src.agent.mcp_client import McpToolbox, McpToolError
from src.analytics import macro_quadrants as mq
from src.analytics import opportunity as op
from src.analytics import quality as q
from src.data import universes
from src.data.yf_client import (
    TICKER_ERRORS,
    fetch_info,
    fetch_many,
    fetch_news,
    fetch_price_history,
    fetch_quote_currency,
)

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 6000
MAX_TOP_N = 25
DEFAULT_TOP_N = 10
DEFAULT_REGION = "United States"
BENCHMARKS = {"EUR": "^STOXX50E", "GBP": "^FTSE", "JPY": "^N225", "CHF": "^SSMI"}
DEFAULT_BENCHMARK = "^GSPC"
MAX_SESSION_WATCHLIST = 60
WATCHLIST_ACTIONS = ("replace", "add", "remove", "reset")
REGION_ALIASES = {
    "us": "United States",
    "usa": "United States",
    "united states": "United States",
    "america": "United States",
    "eu": "Eurozone",
    "europe": "Eurozone",
    "euro area": "Eurozone",
    "eurozone": "Eurozone",
    "world": "Global",
    "global": "Global",
}


class ToolInputError(ValueError):
    """Invalid arguments supplied by the model."""


@dataclass
class AgentContext:
    """Snapshot of the app state the tools can read (built from ``st.session_state``)."""

    quality_table: pd.DataFrame | None = None
    opportunity_table: pd.DataFrame | None = None
    macro_summary: dict[str, Any] | None = None
    universe_name: str = ""
    risk_free_rate: float = op.DEFAULT_RISK_FREE_RATE
    # Effective personal watchlist (session override if any, else the saved one).
    personal_watchlist: dict[str, str] = field(default_factory=dict)
    # Written by ``update_session_watchlist``; applied by the UI after the agent turn.
    watchlist_changed: bool = False
    watchlist_override: dict[str, str] | None = None
    # Stock Picking Quality/Value strategy (session); written by the picking tools.
    picking_settings: Any = None  # StrategySettings; None = default
    picking_results: dict[str, Any] | None = None  # last simulation summary shown in the tab
    picking_changed: bool = False
    picking_override: Any = None  # StrategySettings to apply; None = restore the default


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def to_jsonable(value: Any, digits: int = 2) -> Any:
    """Recursively convert numpy/pandas values; NaN/inf -> None; floats rounded."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v, digits) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return to_jsonable(df.to_dict(orient="records"))


def dumps(result: Any, max_chars: int = MAX_TOOL_RESULT_CHARS) -> str:
    text = json.dumps(to_jsonable(result), ensure_ascii=False, default=str)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + ' …"[truncated]"'
    return text


def _ticker(raw: Any) -> str:
    ticker = str(raw or "").strip().upper()
    if not ticker or " " in ticker or len(ticker) > 20:
        raise ToolInputError(f"Invalid Yahoo Finance ticker: {raw!r}")
    return ticker


def _int(raw: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(raw)))
    except TypeError, ValueError:
        return default


def _float_or_none(raw: Any) -> float | None:
    try:
        return float(raw) if raw is not None and raw != "" else None
    except TypeError, ValueError:
        return None


# ---------------------------------------------------------------------------
# Native tools
# ---------------------------------------------------------------------------


def get_current_screener_snapshot(
    ctx: AgentContext,
    view: str = "quality",
    top_n: int = DEFAULT_TOP_N,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    view = str(view or "quality").strip().lower()
    if view.startswith("opp") or view in {"valuation", "timing", "value"}:
        table, score_col, label = ctx.opportunity_table, op.COL_SCORE, "Opportunity"
    elif view.startswith("qual"):
        table, score_col, label = ctx.quality_table, q.COL_SCORE, "Quality"
    else:
        raise ToolInputError("view must be 'quality' or 'opportunity'")
    if table is None or table.empty:
        return {"error": f"The {label} screener has not been loaded yet in the app."}

    df = table.copy()
    filters = filters if isinstance(filters, dict) else {}
    if (min_score := _float_or_none(filters.get("min_score"))) is not None:
        df = df[df[score_col] >= min_score]
    if label == "Quality":
        if (min_roic := _float_or_none(filters.get("min_roic"))) is not None:
            df = df[df[q.COL_ROIC] >= min_roic]
        if sector := str(filters.get("sector") or "").strip():
            df = df[df[q.COL_SECTOR].astype(str).str.contains(sector, case=False, regex=False)]
    if label == "Opportunity" and (trend := str(filters.get("trend") or "").strip().lower()):
        df = df[df[op.COL_TREND].astype(str).str.lower().str.startswith(trend[:2])]

    n = _int(top_n, DEFAULT_TOP_N, 1, MAX_TOP_N)
    df = df.sort_values(score_col, ascending=False).head(n)
    return {
        "view": label,
        "universe": ctx.universe_name,
        "tickers_in_universe": len(table),
        "tickers_matching": len(df),
        "rows": records(df),
    }


def analyze_single_ticker(ctx: AgentContext, ticker: str) -> dict[str, Any]:
    symbol = _ticker(ticker)
    out: dict[str, Any] = {"ticker": symbol}
    try:
        qm = q.analyze_quality(symbol)
        out["name"] = qm.name
        out["quality"] = {k: v for k, v in qm.as_dict().items() if k not in {"ticker", "name"}}
    except TICKER_ERRORS as exc:
        out["quality_error"] = str(exc)
    try:
        om = op.analyze_opportunity(symbol, ctx.risk_free_rate)
        out.setdefault("name", om.name)
        out["opportunity"] = {k: v for k, v in om.as_dict().items() if k not in {"ticker", "name"}}
        out["regression_z_score_3y"] = om.z_score_3y
    except TICKER_ERRORS as exc:
        out["opportunity_error"] = str(exc)
    if "quality" not in out and "opportunity" not in out:
        return {"error": f"No Yahoo Finance data for {symbol}", **out}
    return out


def _resolve_region(region: Any) -> str:
    raw = str(region or DEFAULT_REGION).strip()
    regions = mq.available_regions()
    for name in regions:
        if name.lower() == raw.lower():
            return name
    alias = REGION_ALIASES.get(raw.lower())
    if alias in regions:
        return alias
    raise ToolInputError(f"Unknown region {raw!r}; use one of {regions}")


def get_macro_regime(ctx: AgentContext, region: str = DEFAULT_REGION) -> dict[str, Any]:
    name = _resolve_region(region)
    try:
        regime = mq.get_macro_regime(name, trail_months=12)
    except (mq.MacroDataError, *TICKER_ERRORS) as exc:
        return {"error": f"Macro data unavailable for {name}: {exc}"}
    history = [
        {"month": idx.strftime("%Y-%m"), "regime": row["Quadrant"]}
        for idx, row in regime.trail.iterrows()
    ]
    return {**regime.summary(), "last_12_months": history}


def cross_reference_quality_and_value(
    ctx: AgentContext, min_quality: float = 60, min_opportunity: float = 50
) -> dict[str, Any]:
    if ctx.quality_table is None or ctx.opportunity_table is None:
        return {"error": "Both screeners must be loaded in the app first."}
    min_q = _float_or_none(min_quality)
    min_o = _float_or_none(min_opportunity)
    min_q = 60.0 if min_q is None else min_q
    min_o = 50.0 if min_o is None else min_o
    quality_cols = [q.COL_TICKER, q.COL_NAME, q.COL_SECTOR, q.COL_SCORE, q.COL_ROIC]
    value_cols = [op.COL_TICKER, op.COL_SCORE, op.COL_TREND, op.COL_ZSCORE, op.COL_UPSIDE]
    merged = ctx.quality_table[quality_cols].merge(
        ctx.opportunity_table[value_cols], on=q.COL_TICKER, how="inner"
    )
    hits = merged[(merged[q.COL_SCORE] >= min_q) & (merged[op.COL_SCORE] >= min_o)]
    hits = hits.assign(_rank=hits[q.COL_SCORE] + hits[op.COL_SCORE])
    hits = hits.sort_values("_rank", ascending=False).drop(columns="_rank").head(MAX_TOP_N)

    macro = ctx.macro_summary
    if macro is None:
        try:
            macro = mq.get_macro_regime(DEFAULT_REGION).summary()
        except (mq.MacroDataError, *TICKER_ERRORS) as exc:
            logger.info("Macro context unavailable: %s", exc)
    macro_context = (
        {k: macro.get(k) for k in ("region", "current_regime", "favored_assets")} if macro else None
    )
    return {
        "universe": ctx.universe_name,
        "min_quality": min_q,
        "min_opportunity": min_o,
        "count": len(hits),
        "matches": records(hits),
        "macro_context": macro_context,
    }


def get_ticker_news(ctx: AgentContext, ticker: str, limit: int = 8) -> dict[str, Any]:
    symbol = _ticker(ticker)
    try:
        news = fetch_news(symbol)
    except TICKER_ERRORS as exc:
        return {"error": f"Could not fetch news for {symbol}: {exc}"}
    n = _int(limit, 8, 1, 15)
    items = [{**item, "summary": item["summary"][:300]} for item in news[:n]]
    return {"ticker": symbol, "count": len(items), "news": items}


def _currency_of(ticker: str) -> str | None:
    try:
        return fetch_quote_currency(ticker)
    except TICKER_ERRORS:
        return None


def price_performance(
    history: pd.DataFrame, period: str, benchmark: pd.Series | None = None
) -> dict[str, Any]:
    """Pure computation behind :func:`get_price_performance` (testable offline)."""
    full = history["Close"].dropna().astype(float)
    close = op.slice_period(full, period)
    if len(close) < 5:
        raise ToolInputError(f"Not enough price history for period {period}")
    start, last = float(close.iloc[0]), float(close.iloc[-1])
    returns = close.pct_change().dropna() * 100
    drawdown = (close / close.cummax() - 1) * 100

    out: dict[str, Any] = {
        "period": period,
        "start_date": close.index[0],
        "end_date": close.index[-1],
        "start_price": start,
        "last_price": last,
        "return_pct": (last / start - 1) * 100,
        "period_high": {"price": close.max(), "date": close.idxmax()},
        "period_low": {"price": close.min(), "date": close.idxmin()},
        "pct_below_period_high": (last / close.max() - 1) * 100,
        "max_drawdown_pct": drawdown.min(),
        "worst_days": [
            {"date": d, "change_pct": v} for d, v in returns.nsmallest(3).items() if v < 0
        ],
        "best_days": [
            {"date": d, "change_pct": v} for d, v in returns.nlargest(3).items() if v > 0
        ],
        "rsi_14": op.rsi(full),
    }
    ma200 = full.rolling(200).mean().iloc[-1]
    if np.isfinite(ma200):
        out["pct_vs_ma200"] = (last / ma200 - 1) * 100
    if len(close) >= 20:
        channel = op.fit_regression_channel(close)
        out["regression_channel"] = {
            "z_score": channel.z_score,
            "trend_cagr_pct": channel.cagr_pct,
        }
    if benchmark is not None:
        bench = benchmark.dropna().astype(float)
        bench = bench[(bench.index >= close.index[0]) & (bench.index <= close.index[-1])]
        if len(bench) >= 2:
            bench_ret = (bench.iloc[-1] / bench.iloc[0] - 1) * 100
            out["benchmark_return_pct"] = bench_ret
            out["relative_performance_pp"] = out["return_pct"] - bench_ret
    return out


def get_price_performance(ctx: AgentContext, ticker: str, period: str = "3mo") -> dict[str, Any]:
    symbol = _ticker(ticker)
    period = str(period or "3mo").strip().lower()
    period = {"3m": "3mo", "6m": "6mo", "1m": "1mo", "12mo": "1y", "1yr": "1y"}.get(period, period)
    if period not in op.PERIOD_OFFSETS:
        raise ToolInputError(f"period must be one of {list(op.PERIOD_OFFSETS)}")
    try:
        history = fetch_price_history(symbol, "10y")
    except TICKER_ERRORS as exc:
        return {"error": f"No price history for {symbol}: {exc}"}
    currency = _currency_of(symbol)
    bench_symbol = BENCHMARKS.get(currency or "", DEFAULT_BENCHMARK)
    try:
        bench = fetch_price_history(bench_symbol, "10y")["Close"]
    except TICKER_ERRORS:
        bench = None
    result = price_performance(history, period, bench)
    return {
        "ticker": symbol,
        "currency": currency,
        "benchmark": bench_symbol if bench is not None else None,
        **result,
    }


def _ticker_list(raw: Any) -> list[str]:
    tokens = raw if isinstance(raw, list | tuple) else str(raw or "").replace(",", " ").split()
    return list(dict.fromkeys(str(tok).strip() for tok in tokens if str(tok).strip()))


def _company_name(info: dict[str, Any], ticker: str) -> str:
    return str(info.get("shortName") or info.get("longName") or ticker)


def update_session_watchlist(
    ctx: AgentContext, action: str = "replace", tickers: Any = None
) -> dict[str, Any]:
    """Override the Personal Watchlist for the current browser session only (never saved)."""
    action = str(action or "replace").strip().lower()
    if action not in WATCHLIST_ACTIONS:
        raise ToolInputError(f"action must be one of {list(WATCHLIST_ACTIONS)}")
    if action == "reset":
        ctx.watchlist_changed, ctx.watchlist_override = True, None
        return {
            "status": "ok",
            "message": "Session override removed: the saved personal watchlist is active again.",
        }

    symbols, invalid = [], []
    for token in _ticker_list(tickers):
        try:
            symbols.append(universes.normalize_ticker(token))
        except ValueError:
            invalid.append(token)
    if not symbols:
        raise ToolInputError("Provide at least one Yahoo Finance ticker in 'tickers'.")

    base = dict(ctx.personal_watchlist)
    if action == "remove":
        new = {t: n for t, n in base.items() if t not in symbols}
        added, removed = [], [t for t in symbols if t in base]
    else:
        to_check = [t for t in symbols if action == "replace" or t not in base]
        batch = fetch_many(to_check, fetch_info)  # validate on Yahoo Finance
        invalid += list(batch.failures)
        valid = {t: _company_name(batch.results[t], t) for t in to_check if t in batch.results}
        if action == "replace":
            new, added, removed = valid, list(valid), [t for t in base if t not in valid]
        else:
            new, added, removed = {**base, **valid}, list(valid), []
    if not new:
        return {"error": "The watchlist would be empty; nothing changed.", "invalid": invalid}
    if len(new) > MAX_SESSION_WATCHLIST:
        return {"error": f"At most {MAX_SESSION_WATCHLIST} tickers; nothing changed."}

    ctx.watchlist_changed, ctx.watchlist_override = True, new
    return {
        "status": "ok",
        "action": action,
        "session_watchlist_size": len(new),
        "added": added,
        "removed": removed,
        "invalid_or_not_found": invalid,
        "note": "Applies to this browser session only (the saved watchlist is unchanged). The "
        "app switches to the Personal Watchlist and reloads the screeners after this answer, "
        "so screener tools still show the previous data during this turn.",
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_ollama(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


_TICKER = {"type": "string", "description": "Yahoo Finance ticker, e.g. AAPL, ASML.AS, MC.PA"}

NATIVE_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "get_current_screener_snapshot",
        "Top rows of the Quality or Opportunity screener currently loaded in the app "
        "(scores and key metrics for the active stock universe).",
        _schema(
            {
                "view": {"type": "string", "enum": ["quality", "opportunity"]},
                "top_n": {"type": "integer", "description": "Rows to return (default 10)"},
                "filters": {
                    "type": "object",
                    "description": "Optional: min_score, min_roic, sector (quality); "
                    "min_score, trend 'uptrend'/'downtrend' (opportunity)",
                },
            },
            ["view"],
        ),
        get_current_screener_snapshot,
    ),
    ToolSpec(
        "analyze_single_ticker",
        "Compute the Quality Score, Opportunity Score, valuation multiples and 3y regression "
        "Z-score for any ticker, even outside the current universe.",
        _schema({"ticker": _TICKER}, ["ticker"]),
        analyze_single_ticker,
    ),
    ToolSpec(
        "get_macro_regime",
        "Current Gave-Darcet macro quadrant (growth vs inflation regime), axis values, recent "
        "changes, last 12 months of regimes and favored asset classes for a region.",
        _schema(
            {"region": {"type": "string", "enum": ["United States", "Eurozone", "Global"]}},
            ["region"],
        ),
        get_macro_regime,
    ),
    ToolSpec(
        "cross_reference_quality_and_value",
        "Stocks of the current universe that are both high quality and attractively valued "
        "(Quality Score >= min_quality and Opportunity Score >= min_opportunity), with the "
        "macro regime as context.",
        _schema(
            {
                "min_quality": {"type": "number", "description": "Default 60"},
                "min_opportunity": {"type": "number", "description": "Default 50"},
            }
        ),
        cross_reference_quality_and_value,
    ),
    ToolSpec(
        "get_ticker_news",
        "Latest Yahoo Finance news headlines for a ticker (title, publisher, date, summary, URL).",
        _schema(
            {"ticker": _TICKER, "limit": {"type": "integer", "description": "Default 8"}},
            ["ticker"],
        ),
        get_ticker_news,
    ),
    ToolSpec(
        "get_price_performance",
        "Quantify a stock's price move over a period: return, high/low, max drawdown, worst "
        "and best days (dates to investigate), performance vs its regional index, regression "
        "channel Z-score, distance to MA200 and RSI. Use first for 'why did X fall/rise'.",
        _schema(
            {
                "ticker": _TICKER,
                "period": {"type": "string", "enum": list(op.PERIOD_OFFSETS)},
            },
            ["ticker", "period"],
        ),
        get_price_performance,
    ),
    ToolSpec(
        "update_session_watchlist",
        "Change the user's Personal Watchlist for this session only (not saved): 'replace' it "
        "with a new list of tickers, 'add' or 'remove' tickers, or 'reset' to the saved list. "
        "Use when the user asks to screen/analyse a custom set of stocks.",
        _schema(
            {
                "action": {"type": "string", "enum": list(WATCHLIST_ACTIONS)},
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Yahoo Finance tickers (not needed for 'reset')",
                },
            },
            ["action"],
        ),
        update_session_watchlist,
    ),
    ToolSpec(
        "get_stock_picking_strategy",
        "Current strategy of the Stock Picking Quality/Value tab (how stocks are selected, "
        "bought and sold), the settings that can be changed, filter examples and the last "
        "backtest results. Call it first for any question about that tab.",
        _schema({}),
        pk.get_stock_picking_strategy,
    ),
    ToolSpec(
        "update_stock_picking_strategy",
        "Change the Stock Picking Quality/Value strategy for this session (unspecified "
        "settings are kept): selection mode, universe ('S&P 100', 'S&P 500', 'Euro Stoxx 50'), "
        "number of buy candidates, minimum Quality Score to buy and keep, entry filters "
        "(ROIC, earnings growth, margins, net debt / EBITDA), valuation filters (P/E vs its "
        "5-year median, forward P/E, PEG), RSI turn-up level, regression "
        "channel length, monthly deposit; reset=true restores the default. The selection is "
        "point in time (no hindsight). The tab re-runs the backtest after the answer.",
        _schema(
            {
                "reset": {"type": "boolean", "description": "Restore the default strategy"},
                "mode": {"type": "string", "enum": ["quality_top", "manual"]},
                "universe": {"type": "string", "enum": ["S&P 100", "S&P 500", "Euro Stoxx 50"]},
                "top_n": {"type": "integer", "description": "Buy candidates, 1-50 (default 20)"},
                "min_quality_score": {
                    "type": "number",
                    "description": "To buy and to keep a line, 0-100 (default 60)",
                },
                "min_roic": {"type": "number", "description": "ROIC in %, e.g. 15"},
                "min_earnings_growth": {
                    "type": "number",
                    "description": "Annualised net income growth in % per year, e.g. 12",
                },
                "min_operating_margin": {"type": "number", "description": "%"},
                "min_net_margin": {"type": "number", "description": "%"},
                "min_fcf_margin": {"type": "number", "description": "%"},
                "max_net_debt_ebitda": {"type": "number", "description": "x, e.g. 1.5"},
                "max_pe_vs_median": {
                    "type": "number",
                    "description": "Trailing P/E / its 5-year median, e.g. 1.0",
                },
                "max_forward_pe": {"type": "number", "description": "e.g. 25 (today only)"},
                "max_peg": {"type": "number", "description": "e.g. 2 (today only)"},
                "clear_filters": {
                    "type": "boolean",
                    "description": "Remove all entry and valuation filters",
                },
                "rsi_threshold": {"type": "number", "description": "Default 30"},
                "channel_years": {"type": "number", "description": "1-5, default 3"},
                "monthly_contribution": {"type": "number", "description": "USD, default 1000"},
                "max_weight_pct": {
                    "type": "number",
                    "description": "Max weight of one stock in the portfolio, %, default 30",
                },
            }
        ),
        pk.update_stock_picking_strategy,
    ),
    ToolSpec(
        "update_stock_picking_pool",
        "Use the user's own stock selection in the Stock Picking Quality/Value tab (session "
        "only; switches the tab to 'My own selection'): 'replace' it with given tickers, 'add' "
        "or 'remove' tickers, or 'reset' to the default selection. The tab then re-runs its "
        "backtest.",
        _schema(
            {
                "action": {"type": "string", "enum": list(pk.POOL_ACTIONS)},
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Yahoo Finance tickers (not needed for 'reset')",
                },
            },
            ["action"],
        ),
        pk.update_stock_picking_pool,
    ),
    ToolSpec(
        "screen_quality_stocks",
        "Find the best quality stocks of a universe matching criteria (ROIC, annual earnings "
        "growth, Quality Score, margins, net debt / EBITDA), ranked by Quality Score. Universe: "
        "'S&P 100' (default), 'Euro Stoxx 50' / 'Europe', or a country (e.g. 'France'). Uses "
        "today's figures. apply_to_pool=true makes the result the Stock Picking tab's manual "
        "selection (hindsight bias; for a backtest, prefer update_stock_picking_strategy). "
        "Slow (fetches ~50-100 stocks): call it once.",
        _schema(
            {
                "universe": {"type": "string", "description": "Default 'S&P 100'"},
                "top_n": {"type": "integer", "description": "Stocks to keep (default 10)"},
                "apply_to_pool": {"type": "boolean"},
                "min_roic": {"type": "number", "description": "ROIC in %, e.g. 15"},
                "min_earnings_growth": {
                    "type": "number",
                    "description": "Annualised net income growth in % per year, e.g. 12",
                },
                "min_quality_score": {"type": "number", "description": "0-100"},
                "min_operating_margin": {"type": "number", "description": "%"},
                "min_net_margin": {"type": "number", "description": "%"},
                "min_fcf_margin": {"type": "number", "description": "%"},
                "max_net_debt_ebitda": {"type": "number", "description": "x, e.g. 1.5"},
            }
        ),
        pk.screen_quality_stocks,
    ),
)


@dataclass
class Toolbox:
    """Native tools + optional MCP tools behind a single ``execute(name, args)`` entrypoint."""

    context: AgentContext
    native: tuple[ToolSpec, ...] = NATIVE_TOOLS
    mcp: McpToolbox | None = None
    _native_by_name: dict[str, ToolSpec] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._native_by_name = {t.name: t for t in self.native}

    @property
    def names(self) -> list[str]:
        mcp_names = [t.qualified_name for t in self.mcp.tools] if self.mcp else []
        return [*self._native_by_name, *mcp_names]

    @property
    def has_web(self) -> bool:
        return bool(self.mcp and self.mcp.tools)

    def ollama_tools(self) -> list[dict[str, Any]]:
        tools = [t.to_ollama() for t in self.native]
        if self.mcp:
            tools.extend(t.to_ollama() for t in self.mcp.tools)
        return tools

    def execute(self, name: str, arguments: dict[str, Any] | None) -> str:
        """Run a tool and return its (truncated) text result; never raises."""
        args = dict(arguments or {})
        spec = self._native_by_name.get(name)
        try:
            if spec is not None:
                allowed = set(spec.parameters.get("properties", {}))
                kwargs = {k: v for k, v in args.items() if k in allowed}  # drop invented args
                return dumps(spec.handler(self.context, **kwargs))
            if self.mcp is not None and self.mcp.find(name) is not None:
                return self.mcp.call(name, args)
            return dumps({"error": f"Unknown tool {name!r}. Available: {self.names}"})
        except (ToolInputError, McpToolError, pk.PickingToolError) as exc:
            return dumps({"error": str(exc)})
        except (*TICKER_ERRORS, mq.MacroDataError) as exc:
            logger.warning("Tool %s failed: %r", name, exc)
            return dumps({"error": f"{name} failed: {exc}"})

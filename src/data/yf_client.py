"""Cached, rate-limit-friendly Yahoo Finance fetchers.

Design notes
------------
* Every network call goes through :func:`with_retry` (exponential backoff on transient
  errors only). Backoff sleeps happen inside worker threads, never in the Streamlit
  script thread.
* Per-ticker fetchers are wrapped with ``st.cache_data`` so repeated reruns and the
  LLM agent tools share the same cache. ``st.cache_data`` is thread-safe and also
  works outside a Streamlit runtime (tests, scripts).
* :func:`fetch_many` fans out per-ticker fetches over a bounded thread pool
  (``max_workers=5``) and reports progress from the calling thread, so the UI can
  drive an ``st.progress`` bar safely.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from curl_cffi.requests.exceptions import RequestException as CurlRequestException
from yfinance.exceptions import YFException, YFRateLimitError

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600
DEFAULT_MAX_WORKERS = 5
OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class DataUnavailableError(Exception):
    """Raised when Yahoo returns no usable data for a ticker."""


# Errors worth retrying: rate limiting and network/transport failures.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    YFRateLimitError,
    requests.RequestException,
    CurlRequestException,
    ConnectionError,
    TimeoutError,
)

# Errors that mean "this ticker could not be loaded" — reported, never fatal for a batch.
# yfinance occasionally surfaces malformed Yahoo payloads as KeyError/IndexError/TypeError.
TICKER_ERRORS: tuple[type[BaseException], ...] = (
    *TRANSIENT_ERRORS,
    DataUnavailableError,
    YFException,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    AttributeError,
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def with_retry[T](
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` and retry transient failures with exponential backoff + jitter.

    Delays are ``base_delay * 2**k`` (+ up to 25% jitter) for k = 0..attempts-2.
    Non-transient errors propagate immediately.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(attempts):
        try:
            return fn()
        except TRANSIENT_ERRORS as exc:
            if attempt == attempts - 1:
                raise
            delay = base_delay * (2**attempt)
            delay += random.uniform(0, delay * 0.25)
            logger.warning(
                "Transient Yahoo error (%s), retry %d/%d in %.1fs",
                type(exc).__name__,
                attempt + 1,
                attempts - 1,
                delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten ``yf.download`` MultiIndex columns ``(Price, Ticker)`` for a single ticker.

    For a single-ticker frame the ticker level is dropped; otherwise the first level
    (price field) is kept, mirroring the notebook's ``get_level_values(0)``.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    out = df.copy()
    out.columns = out.columns.get_level_values(0)
    return out.loc[:, ~out.columns.duplicated()]


def extract_closes(df: pd.DataFrame, tickers: Iterable[str]) -> pd.DataFrame:
    """Return a ``Close`` price frame with one flat column per ticker."""
    tickers = list(tickers)
    if df is None or df.empty:
        return pd.DataFrame(columns=tickers, dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0)
        if "Close" in level0:
            closes = df.xs("Close", axis=1, level=0)
        else:  # group_by="ticker" layout: (Ticker, Price)
            closes = df.xs("Close", axis=1, level=1)
    elif "Close" in df.columns and len(tickers) == 1:
        closes = df[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        closes = df
    closes = closes.copy()
    closes.columns = [str(c) for c in closes.columns]
    return closes.reindex(columns=tickers).astype(float)


def _naive_index(df: pd.DataFrame) -> pd.DataFrame:
    """Drop timezone info so series from different exchanges can be aligned by date."""
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


# ---------------------------------------------------------------------------
# Per-ticker fetchers (cached)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FundamentalData:
    """Raw yfinance fundamentals for one ticker (statements: most recent period first)."""

    ticker: str
    info: dict[str, Any] = field(default_factory=dict)
    income_annual: pd.DataFrame = field(default_factory=pd.DataFrame)
    income_quarterly: pd.DataFrame = field(default_factory=pd.DataFrame)
    balance_sheet: pd.DataFrame = field(default_factory=pd.DataFrame)
    cashflow: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def name(self) -> str:
        return str(self.info.get("shortName") or self.info.get("longName") or self.ticker)


def _statement(getter: Callable[[], pd.DataFrame | None]) -> pd.DataFrame:
    df = with_retry(getter)
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_fundamentals(ticker: str) -> FundamentalData:
    """Fetch ``info`` + annual/quarterly income statement, balance sheet and cash flow."""
    tk = yf.Ticker(ticker)
    info = with_retry(lambda: tk.info) or {}
    data = FundamentalData(
        ticker=ticker,
        info=dict(info),
        income_annual=_statement(lambda: tk.income_stmt),
        income_quarterly=_statement(lambda: tk.quarterly_income_stmt),
        balance_sheet=_statement(lambda: tk.balance_sheet),
        cashflow=_statement(lambda: tk.cashflow),
    )
    if data.income_annual.empty and data.balance_sheet.empty:
        raise DataUnavailableError(f"{ticker}: no financial statements returned by Yahoo")
    return data


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_info(ticker: str) -> dict[str, Any]:
    """Fetch only the ``info`` dictionary (lighter than full fundamentals)."""
    info = with_retry(lambda: yf.Ticker(ticker).info) or {}
    if not info:
        raise DataUnavailableError(f"{ticker}: empty info payload")
    return dict(info)


NEWS_TTL_SECONDS = 900


def parse_news_item(item: dict[str, Any]) -> dict[str, str] | None:
    """Flatten one ``yf.Ticker.news`` entry (2025+ ``content`` payload or legacy flat one)."""
    content = item.get("content") if isinstance(item.get("content"), dict) else item
    title = (content.get("title") or "").strip()
    if not title:
        return None
    provider = content.get("provider") or {}
    url_obj = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
    published = content.get("pubDate") or content.get("displayTime") or ""
    if not published and isinstance(item.get("providerPublishTime"), int | float):
        published = pd.Timestamp(item["providerPublishTime"], unit="s").isoformat()
    return {
        "title": title,
        "publisher": (provider.get("displayName", "") if isinstance(provider, dict) else "")
        or str(item.get("publisher", "")),
        "published": str(published),
        "summary": (content.get("summary") or content.get("description") or "").strip(),
        "url": (url_obj.get("url", "") if isinstance(url_obj, dict) else "")
        or str(item.get("link", "")),
    }


@st.cache_data(ttl=NEWS_TTL_SECONDS, show_spinner=False)
def fetch_news(ticker: str) -> list[dict[str, str]]:
    """Latest Yahoo Finance headlines for ``ticker``, newest first."""
    raw = with_retry(lambda: yf.Ticker(ticker).news) or []
    items = [parsed for item in raw if (parsed := parse_news_item(item)) is not None]
    return sorted(items, key=lambda n: n["published"], reverse=True)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_price_history(ticker: str, period: str = "10y") -> pd.DataFrame:
    """Daily adjusted OHLCV history with a timezone-naive DatetimeIndex."""
    hist = with_retry(lambda: yf.Ticker(ticker).history(period=period, auto_adjust=True))
    if hist is None or hist.empty or "Close" not in hist.columns:
        raise DataUnavailableError(f"{ticker}: no price history for period={period}")
    hist = flatten_columns(hist)
    cols = [c for c in OHLCV_COLUMNS if c in hist.columns]
    return _naive_index(hist[cols].dropna(subset=["Close"]))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_trading_history(ticker: str) -> pd.DataFrame:
    """Full daily history for trading simulations: ``Close`` (split-adjusted, the price
    actually paid), ``Adj Close`` (dividends reinvested) and cash ``Dividends`` per share on
    their ex-date. Timezone-naive index."""
    hist = with_retry(
        lambda: yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
    )
    if hist is None or hist.empty or "Close" not in hist.columns:
        raise DataUnavailableError(f"{ticker}: no price history")
    hist = flatten_columns(hist)
    if "Adj Close" not in hist.columns:
        hist["Adj Close"] = hist["Close"]
    if "Dividends" not in hist.columns:
        hist["Dividends"] = 0.0
    out = hist[["Close", "Adj Close", "Dividends"]].dropna(subset=["Close"])
    return _naive_index(out).sort_index()


MISSING_RETRIES = 2  # extra downloads of the tickers Yahoo returned empty


class IncompleteDownloadError(Exception):
    """Some tickers came back empty (Yahoo rate limiting returns no data, not an error).
    Raised inside the cached function so the partial frame is never cached."""

    def __init__(self, closes: pd.DataFrame, missing: list[str]) -> None:
        super().__init__(f"No Yahoo data for {missing}")
        self.closes, self.missing = closes, missing


def _download_once(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    raw = with_retry(
        lambda: yf.download(
            list(tickers),
            period=period,
            auto_adjust=True,
            progress=False,
            threads=False,
            group_by="column",
        )
    )
    closes = extract_closes(raw if raw is not None else pd.DataFrame(), tickers)
    return _naive_index(closes).sort_index()


def _missing(closes: pd.DataFrame, tickers: Iterable[str]) -> list[str]:
    return [t for t in tickers if t not in closes.columns or closes[t].isna().all()]


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _download_complete(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    """Download, then download again (with backoff) the tickers that came back empty;
    raise :class:`IncompleteDownloadError` if some are still empty (not cached)."""
    closes = _download_once(tickers, period)
    for attempt in range(MISSING_RETRIES):
        missing = _missing(closes, tickers)
        if not missing:
            return closes
        delay = 1.0 * 2**attempt
        logger.warning("Yahoo returned no data for %s, retry in %.0fs", missing, delay)
        time.sleep(delay)
        again = _download_once(tuple(missing), period)
        closes = closes.drop(columns=missing).join(again, how="outer")
        closes = closes.reindex(columns=list(tickers)).sort_index()
    missing = _missing(closes, tickers)
    if missing:
        raise IncompleteDownloadError(closes, missing)
    return closes


def download_closes(tickers: tuple[str, ...], period: str = "max") -> pd.DataFrame:
    """Batch-download daily adjusted closes for several tickers (one column per ticker).

    ``tickers`` is a tuple so the call is hashable for caching. Columns for tickers
    Yahoo could not serve are entirely NaN; such incomplete results are retried and never
    cached, so a temporary Yahoo block does not stick for the cache lifetime.
    """
    try:
        return _download_complete(tickers, period)
    except IncompleteDownloadError as exc:
        logger.warning("Incomplete Yahoo download (not cached): %s", exc)
        return exc.closes


class _UnknownCurrencyError(Exception):
    """No currency in Yahoo's answer: not cached, retried on the next call."""


@st.cache_data(ttl=86400, show_spinner=False)
def _quote_currency(ticker: str) -> str:
    currency = fetch_info(ticker).get("currency")
    if not currency:
        raise _UnknownCurrencyError(ticker)
    return str(currency).upper()


def fetch_quote_currency(ticker: str) -> str | None:
    """ISO currency in which Yahoo quotes the ticker (e.g. ``"USD"``, ``"EUR"``); ``None``
    when Yahoo cannot tell (failures are not cached)."""
    try:
        return _quote_currency(ticker)
    except (_UnknownCurrencyError, *TICKER_ERRORS) as exc:
        logger.warning("Could not read quote currency for %s: %s", ticker, exc)
        return None


# ---------------------------------------------------------------------------
# Batch fan-out
# ---------------------------------------------------------------------------


@dataclass
class BatchResult[T]:
    """Outcome of a batch fetch: successful results and per-ticker failure reasons."""

    results: dict[str, T] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)


ProgressCallback = Callable[[int, int, str], None]


def fetch_many[T](
    tickers: Iterable[str],
    fetch_fn: Callable[[str], T],
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
    on_progress: ProgressCallback | None = None,
) -> BatchResult[T]:
    """Run ``fetch_fn`` for each ticker on a bounded thread pool.

    ``on_progress(done, total, ticker)`` is invoked from the calling thread after each
    completion, so it may safely update Streamlit elements.
    """
    unique = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    outcome: BatchResult[T] = BatchResult()
    if not unique:
        return outcome

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="yf") as pool:
        futures: dict[Future[T], str] = {pool.submit(fetch_fn, t): t for t in unique}
        for done, future in enumerate(as_completed(futures), start=1):
            ticker = futures[future]
            try:
                outcome.results[ticker] = future.result()
            except TICKER_ERRORS as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("Skipping %s — %s", ticker, reason)
                outcome.failures[ticker] = reason
            if on_progress is not None:
                on_progress(done, len(unique), ticker)

    # Preserve the caller's ticker order.
    outcome.results = {t: outcome.results[t] for t in unique if t in outcome.results}
    return outcome


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def download_monthly(
    tickers: tuple[str, ...], chunk: int = 100
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Month-end split-adjusted closes (not dividend-adjusted) and split ratios (0 = none)
    for many tickers, indexed by month-end. Downloaded in chunks; tickers Yahoo cannot serve
    are left out."""
    closes, splits = [], []
    for i in range(0, len(tickers), chunk):
        part = list(tickers[i : i + chunk])
        raw = with_retry(
            lambda part=part: yf.download(
                part,
                period="max",
                interval="1mo",
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=True,
                group_by="column",
            )
        )
        if raw is None or raw.empty:
            continue
        raw = _naive_index(raw)
        closes.append(extract_closes(raw, part))
        if isinstance(
            raw.columns, pd.MultiIndex
        ) and "Stock Splits" in raw.columns.get_level_values(0):
            sp = raw.xs("Stock Splits", axis=1, level=0).copy()
            sp.columns = [str(c) for c in sp.columns]
            splits.append(sp.reindex(columns=part).astype(float))
    if not closes:
        return pd.DataFrame(), pd.DataFrame()

    def month_end(df: pd.DataFrame, how: str) -> pd.DataFrame:
        df = df.sort_index()
        df.index = df.index + pd.offsets.MonthEnd(0)
        return df.groupby(level=0).last() if how == "last" else df.groupby(level=0).max()

    close = month_end(pd.concat(closes, axis=1), "last").dropna(axis=1, how="all")
    split = month_end(pd.concat(splits, axis=1), "max").fillna(0.0) if splits else pd.DataFrame()
    return close, split.reindex(columns=close.columns).fillna(0.0)

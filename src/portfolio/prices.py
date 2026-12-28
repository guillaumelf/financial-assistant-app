"""Latest euro price of each instrument: justETF by ISIN first, Yahoo Finance as the fallback.

Yahoo prices are converted to euros with the ``EUR<CCY>=X`` rate (pence-quoted London lines,
``GBp``, are divided by 100). Manually priced instruments (SCPI, euro fund, savings accounts)
are valued in the Transactions page instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.data.justetf_client import EurQuote, fetch_eur_quote, is_isin
from src.data.yf_client import TICKER_ERRORS, download_closes, fetch_info, fetch_quote_currency

SOURCE_JUSTETF = "justETF"
SOURCE_YAHOO = "Yahoo"
MAX_WORKERS = 5
# Yahoo quotes some lines in a currency sub-unit (case matters: "GBp" = pence).
SUBUNITS = {
    "GBp": ("GBP", 100.0),
    "GBX": ("GBP", 100.0),
    "ZAc": ("ZAR", 100.0),
    "ILA": ("ILS", 100.0),
}


@dataclass(frozen=True)
class Price:
    value: float  # euros per unit
    day: date | None
    source: str


def _last(series: pd.Series) -> tuple[float, date] | None:
    s = series.dropna()
    if s.empty:
        return None
    return float(s.iloc[-1]), pd.Timestamp(s.index[-1]).date()


def yahoo_eur_price(ticker: str) -> Price | None:
    """Last Yahoo close converted to euros, or ``None``."""
    if fetch_quote_currency(ticker) is None:
        return None
    try:
        raw = str(fetch_info(ticker).get("currency") or "")
    except TICKER_ERRORS:
        return None
    raw_currency, divisor = SUBUNITS.get(raw, (raw.upper(), 1.0))
    closes = download_closes((ticker,), "1mo")
    last = _last(closes[ticker]) if ticker in closes.columns else None
    if last is None:
        return None
    price, day = last
    price /= divisor
    if raw_currency != "EUR":
        fx_ticker = f"EUR{raw_currency}=X"
        fx = download_closes((fx_ticker,), "1mo")
        rate = _last(fx[fx_ticker]) if fx_ticker in fx.columns else None
        if rate is None or rate[0] <= 0:
            return None
        price /= rate[0]
    return Price(price, day, SOURCE_YAHOO) if math.isfinite(price) and price > 0 else None


def latest_price(
    isin: str | None,
    ticker: str | None,
    justetf: Callable[[str], EurQuote | None] = fetch_eur_quote,
    yahoo: Callable[[str], Price | None] = yahoo_eur_price,
) -> Price | None:
    """justETF quote when the ISIN is known there, else the Yahoo close in euros."""
    if is_isin(isin):
        quote = justetf(str(isin).strip().upper())
        if quote is not None:
            return Price(quote.price, quote.day, SOURCE_JUSTETF)
    if ticker:
        return yahoo(ticker)
    return None


def price_table(
    instruments: pd.DataFrame,
    justetf: Callable[[str], EurQuote | None] = fetch_eur_quote,
    yahoo: Callable[[str], Price | None] = yahoo_eur_price,
) -> pd.DataFrame:
    """One row per market-priced instrument: id, price (EUR), date, source (NaN if unpriced).

    Fetched over a small thread pool (``MAX_WORKERS``), like the Yahoo batch loaders."""
    market = instruments[instruments["pricing"] == "market"]

    def one(r: tuple) -> dict:
        isin = None if pd.isna(r.isin) else r.isin
        ticker = None if pd.isna(r.ticker) else r.ticker
        p = latest_price(isin, ticker, justetf, yahoo)
        return {
            "id": int(r.id),
            "price": p.value if p else float("nan"),
            "price_date": p.day if p else None,
            "source": p.source if p else None,
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows = list(pool.map(one, market.itertuples(index=False)))
    return pd.DataFrame(rows, columns=["id", "price", "price_date", "source"])


def eur_closes(tickers: tuple[str, ...], period: str = "5y") -> pd.DataFrame:
    """Daily Yahoo closes converted to euros (one column per ticker; unknown currency or
    missing FX rate -> column left out)."""
    if not tickers:
        return pd.DataFrame()
    closes = download_closes(tuple(tickers), period)
    out = {}
    fx_needed: dict[str, tuple[str, float]] = {}
    for t in tickers:
        if t not in closes.columns or fetch_quote_currency(t) is None:
            continue
        try:
            raw = str(fetch_info(t).get("currency") or "")
        except TICKER_ERRORS:
            continue
        fx_needed[t] = SUBUNITS.get(raw, (raw.upper(), 1.0))
    fx_tickers = tuple(sorted({f"EUR{c}=X" for c, _ in fx_needed.values() if c != "EUR"}))
    fx = download_closes(fx_tickers, period) if fx_tickers else pd.DataFrame()
    for t, (currency, divisor) in fx_needed.items():
        series = closes[t] / divisor
        if currency != "EUR":
            rate = fx.get(f"EUR{currency}=X")
            if rate is None or rate.dropna().empty:
                continue
            series = series / rate.reindex(series.index).ffill()
        out[t] = series
    return pd.DataFrame(out).sort_index()

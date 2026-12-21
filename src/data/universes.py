"""Stock universes: Personal Watchlist, S&P 100 and Euro Stoxx 50.

Index constituents are scraped from Wikipedia (cached 24h) with a local fallback
snapshot in ``config/watchlists.json``. The personal watchlist defaults to the
notebook's list and user edits are persisted to ``config/user_watchlist.json``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
WATCHLISTS_PATH = CONFIG_DIR / "watchlists.json"
USER_WATCHLIST_PATH = CONFIG_DIR / "user_watchlist.json"

SP100_URL = "https://en.wikipedia.org/wiki/S%26P_100"
EUROSTOXX50_URL = "https://en.wikipedia.org/wiki/EURO_STOXX_50"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; equity-decision-support/0.1)"}
HTTP_TIMEOUT_SECONDS = 15

# Wikipedia "Main listing" exchange label -> Yahoo Finance suffix.
EXCHANGE_SUFFIXES: dict[str, str] = {
    "euronext paris": ".PA",
    "fwb": ".DE",
    "xetra": ".DE",
    "frankfurt stock exchange": ".DE",
    "euronext amsterdam": ".AS",
    "bit": ".MI",
    "borsa italiana": ".MI",
    "euronext milan": ".MI",
    "bmad": ".MC",
    "bme": ".MC",
    "madrid stock exchange": ".MC",
    "euronext brussels": ".BR",
    "nasdaq helsinki": ".HE",
    "euronext dublin": ".IR",
    "euronext lisbon": ".LS",
}
KNOWN_SUFFIXES = frozenset(EXCHANGE_SUFFIXES.values())

# Yahoo symbols: letters/digits/dash, optional exchange suffix (".PA"), or index/FX/futures.
_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")


class UniverseName(StrEnum):
    PERSONAL = "Personal Watchlist"
    SP100 = "S&P 100"
    EUROSTOXX50 = "Euro Stoxx 50"


@dataclass(frozen=True)
class Universe:
    """A resolved basket of tickers (ticker -> display name)."""

    name: str
    tickers: dict[str, str]
    source: str  # "live", "fallback", "default" or "user"
    warning: str | None = None


class ScrapeError(Exception):
    """Raised when constituents cannot be scraped or parsed."""


# ---------------------------------------------------------------------------
# Ticker normalisation
# ---------------------------------------------------------------------------


def normalize_ticker(raw: str) -> str:
    """Upper-case and strip a user-entered ticker; raise ``ValueError`` if malformed."""
    ticker = raw.strip().upper()
    if not _TICKER_RE.match(ticker):
        raise ValueError(f"Invalid ticker symbol: {raw!r}")
    return ticker


def us_symbol_to_yahoo(symbol: str) -> str:
    """Convert share-class dots to Yahoo dashes (``BRK.B`` -> ``BRK-B``)."""
    return symbol.strip().upper().replace(".", "-")


def listing_to_yahoo(main_listing: str) -> str:
    """Map a Wikipedia ``"Exchange: SYMBOL"`` listing to a Yahoo ticker.

    >>> listing_to_yahoo("Nasdaq Helsinki: NDA FI")
    'NDA-FI.HE'
    """
    exchange, sep, symbol = main_listing.partition(":")
    if not sep:
        raise ScrapeError(f"Unrecognised listing format: {main_listing!r}")
    suffix = EXCHANGE_SUFFIXES.get(exchange.strip().lower())
    if suffix is None:
        raise ScrapeError(f"Unknown exchange in listing: {main_listing!r}")
    clean_symbol = re.sub(r"\s+", "-", symbol.strip().upper())
    return f"{clean_symbol}{suffix}"


def resolve_eurostoxx_ticker(ticker_cell: object, listing_cell: object) -> str:
    """Prefer Wikipedia's ticker column when it carries a known suffix; else map the listing."""
    if isinstance(ticker_cell, str):
        candidate = ticker_cell.strip().upper()
        if any(candidate.endswith(sfx) for sfx in KNOWN_SUFFIXES):
            return candidate
    if isinstance(listing_cell, str):
        return listing_to_yahoo(listing_cell)
    raise ScrapeError(f"Cannot resolve ticker from {ticker_cell!r} / {listing_cell!r}")


# ---------------------------------------------------------------------------
# Wikipedia scraping
# ---------------------------------------------------------------------------


def _fetch_tables(url: str) -> list[pd.DataFrame]:
    try:
        response = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ScrapeError(f"HTTP error fetching {url}: {exc}") from exc
    try:
        return pd.read_html(StringIO(response.text))
    except ValueError as exc:  # "No tables found"
        raise ScrapeError(f"No HTML tables at {url}") from exc


def _find_table(tables: list[pd.DataFrame], required: set[str], min_rows: int) -> pd.DataFrame:
    for table in tables:
        columns = {str(c).strip() for c in table.columns}
        if required <= columns and len(table) >= min_rows:
            return table
    raise ScrapeError(f"No table with columns {sorted(required)} and >= {min_rows} rows")


def parse_sp100_table(tables: list[pd.DataFrame]) -> dict[str, str]:
    table = _find_table(tables, {"Symbol", "Name"}, min_rows=90)
    out: dict[str, str] = {}
    for symbol, name in zip(table["Symbol"], table["Name"], strict=True):
        if isinstance(symbol, str) and symbol.strip():
            out[us_symbol_to_yahoo(symbol)] = str(name).strip()
    if len(out) < 90:
        raise ScrapeError(f"S&P 100 table parsed only {len(out)} tickers")
    return out


def parse_eurostoxx50_table(tables: list[pd.DataFrame]) -> dict[str, str]:
    table = _find_table(tables, {"Name", "Main listing"}, min_rows=45)
    tickers = table["Ticker"] if "Ticker" in table.columns else [None] * len(table)
    out: dict[str, str] = {}
    for ticker_cell, listing, name in zip(
        tickers, table["Main listing"], table["Name"], strict=True
    ):
        try:
            out[resolve_eurostoxx_ticker(ticker_cell, listing)] = str(name).strip()
        except ScrapeError as exc:
            logger.warning("Euro Stoxx 50 row skipped: %s", exc)
    if len(out) < 45:
        raise ScrapeError(f"Euro Stoxx 50 table parsed only {len(out)} tickers")
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def scrape_sp100() -> dict[str, str]:
    return parse_sp100_table(_fetch_tables(SP100_URL))


@st.cache_data(ttl=86400, show_spinner=False)
def scrape_eurostoxx50() -> dict[str, str]:
    return parse_eurostoxx50_table(_fetch_tables(EUROSTOXX50_URL))


# ---------------------------------------------------------------------------
# Config files
# ---------------------------------------------------------------------------


def load_watchlists_config(path: Path = WATCHLISTS_PATH) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _fallback(key: str, path: Path = WATCHLISTS_PATH) -> dict[str, str]:
    return dict(load_watchlists_config(path)[key]["tickers"])


def default_personal_watchlist(path: Path = WATCHLISTS_PATH) -> dict[str, str]:
    return _fallback("personal_watchlist", path)


def load_personal_watchlist(
    user_path: Path = USER_WATCHLIST_PATH, default_path: Path = WATCHLISTS_PATH
) -> tuple[dict[str, str], str]:
    """Return the user's persisted watchlist if present and valid, else the default one."""
    if user_path.exists():
        try:
            with user_path.open(encoding="utf-8") as fh:
                data = json.load(fh)
            tickers = data.get("tickers") if isinstance(data, dict) else None
            if isinstance(tickers, dict) and tickers:
                return {str(k): str(v) for k, v in tickers.items()}, "user"
            logger.warning("Ignoring malformed %s", user_path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s: %s", user_path, exc)
    return default_personal_watchlist(default_path), "default"


def save_personal_watchlist(tickers: dict[str, str], user_path: Path = USER_WATCHLIST_PATH) -> None:
    """Persist the watchlist atomically (write to temp file then rename)."""
    payload = {"description": "Personal watchlist edited from the UI.", "tickers": tickers}
    tmp = user_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(user_path)


def reset_personal_watchlist(user_path: Path = USER_WATCHLIST_PATH) -> None:
    user_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def get_universe(name: UniverseName | str) -> Universe:
    """Resolve a universe, falling back to the local snapshot when scraping fails."""
    name = UniverseName(name)
    if name is UniverseName.PERSONAL:
        tickers, source = load_personal_watchlist()
        return Universe(name.value, tickers, source)

    scraper, fallback_key = {
        UniverseName.SP100: (scrape_sp100, "sp100_fallback"),
        UniverseName.EUROSTOXX50: (scrape_eurostoxx50, "eurostoxx50_fallback"),
    }[name]
    try:
        return Universe(name.value, scraper(), "live")
    except ScrapeError as exc:
        logger.warning("%s scraping failed, using fallback snapshot: %s", name.value, exc)
        return Universe(
            name.value,
            _fallback(fallback_key),
            "fallback",
            warning=f"Live constituents unavailable ({exc}); using local snapshot.",
        )

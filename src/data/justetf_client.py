"""justETF euro prices by ISIN (Portfolio Tracker only; Yahoo Finance stays the fallback).

justETF has no official API: these are the public JSON endpoints its own web pages use (no
key). Only public ISINs are sent. Failures are never cached, so a temporary outage or a
changed endpoint falls back to Yahoo and is retried on the next call.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests
import streamlit as st

from src.data.yf_client import with_retry

log = logging.getLogger(__name__)

BASE_URL = "https://www.justetf.com/api/etfs/{isin}/{endpoint}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; portfolio-tracker)",
    "Accept": "application/json",
}
TIMEOUT_S = 15
QUOTE_TTL_SECONDS = 4 * 3600
HISTORY_TTL_SECONDS = 12 * 3600
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


class JustEtfError(RuntimeError):
    """No usable justETF answer for an ISIN."""


@dataclass(frozen=True)
class EurQuote:
    price: float
    day: date | None
    venue: str = ""


def is_isin(value: str | None) -> bool:
    return bool(value) and bool(ISIN_RE.match(str(value).strip().upper()))


def _get(isin: str, endpoint: str, params: dict[str, str]) -> dict:
    if not is_isin(isin):
        raise JustEtfError(f"Not an ISIN: {isin!r}")
    url = BASE_URL.format(isin=isin.strip().upper(), endpoint=endpoint)

    def call() -> dict:
        response = requests.get(
            url, params={"locale": "en", "currency": "EUR", **params}, headers=HEADERS,
            timeout=TIMEOUT_S,
        )  # fmt: skip
        if response.status_code == 404:
            raise JustEtfError(f"justETF does not know {isin}")
        response.raise_for_status()
        return response.json()

    try:
        return with_retry(call)
    except (requests.RequestException, ValueError) as exc:
        raise JustEtfError(f"justETF request failed for {isin}: {exc}") from exc


def _raw(node: object) -> float:
    value = node.get("raw") if isinstance(node, dict) else None
    if value is None:
        raise JustEtfError("Missing value in justETF payload")
    return float(value)


def parse_quote(payload: dict) -> EurQuote:
    price = _raw(payload.get("latestQuote"))
    if price <= 0:
        raise JustEtfError("Non-positive justETF price")
    day = payload.get("latestQuoteDate")
    return EurQuote(
        price=price,
        day=date.fromisoformat(day) if day else None,
        venue=str(payload.get("quoteTradingVenue") or ""),
    )


def parse_history(payload: dict) -> pd.Series:
    points = payload.get("series") or []
    values = {pd.Timestamp(p["date"]): _raw(p.get("value")) for p in points if p.get("date")}
    if not values:
        raise JustEtfError("Empty justETF price history")
    return pd.Series(values, name="price_eur").sort_index()


@st.cache_data(ttl=QUOTE_TTL_SECONDS, show_spinner=False)
def _quote(isin: str) -> EurQuote:
    return parse_quote(_get(isin, "quote", {}))


def fetch_eur_quote(isin: str) -> EurQuote | None:
    """Latest euro price of an ETF / ETC / ETP / stock by ISIN, or ``None`` (not cached)."""
    try:
        return _quote(isin.strip().upper())
    except JustEtfError as exc:
        log.warning("justETF quote unavailable: %s", exc)
        return None


@st.cache_data(ttl=HISTORY_TTL_SECONDS, show_spinner=False)
def _history(isin: str, start: date) -> pd.Series:
    params = {
        "valuesType": "MARKET_VALUE",
        "reduceData": "false",
        "includeDividends": "false",
        "dateFrom": start.isoformat(),
    }
    return parse_history(_get(isin, "performance-chart", params))


def fetch_eur_history(isin: str, start: date) -> pd.Series | None:
    """Daily euro prices since ``start`` (``None`` if justETF cannot serve them)."""
    try:
        return _history(isin.strip().upper(), start)
    except JustEtfError as exc:
        log.warning("justETF history unavailable: %s", exc)
        return None

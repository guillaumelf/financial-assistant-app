"""FRED (Federal Reserve Bank of St. Louis) series: the only non-Yahoo data source.

Yahoo Finance has no US inflation series, so the US CPI used for the real 10-year rate
(Enhanced Brown Portfolio gold filter) comes from FRED's public CSV endpoint (no API key).
"""

from __future__ import annotations

import io
import logging

import pandas as pd
import requests
import streamlit as st

from src.data.yf_client import with_retry

log = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
TIMEOUT_S = 30


class FredError(RuntimeError):
    """A FRED series could not be downloaded or parsed."""


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    """``observation_date,<ID>`` CSV -> float Series (missing values such as ``.`` dropped)."""
    try:
        frame = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True)
    except (ValueError, pd.errors.ParserError) as exc:
        raise FredError(f"Unreadable FRED payload for {series_id}") from exc
    if series_id not in frame.columns:
        raise FredError(f"FRED payload has no {series_id} column")
    values = pd.to_numeric(frame[series_id], errors="coerce").dropna()
    if values.empty:
        raise FredError(f"FRED series {series_id} is empty")
    values.index = pd.DatetimeIndex(values.index)
    return values.rename(series_id)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_fred_series(series_id: str) -> pd.Series:
    """Full history of a FRED series (cached 24h)."""

    def call() -> str:
        response = requests.get(FRED_CSV_URL, params={"id": series_id}, timeout=TIMEOUT_S)
        response.raise_for_status()
        return response.text

    try:
        text = with_retry(call)
    except requests.RequestException as exc:
        log.warning("FRED download failed for %s: %s", series_id, exc)
        raise FredError(f"Could not download FRED series {series_id}: {exc}") from exc
    return parse_fred_csv(text, series_id)

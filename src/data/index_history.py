"""Point-in-time S&P 500 membership, rebuilt from Wikipedia.

* "List of S&P 500 companies": current members with their GICS sub-industry, SEC CIK and
  date added.
* "Historical components of the S&P 500": dated additions and removals.

Each ticker gets membership intervals ``[start, end)``: current members from their date
added, removed members from their last addition (or the beginning of the data) to their
removal date. The S&P 100 of a past date is then the 100 largest members by market cap
(see :mod:`src.analytics.quality_history`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from io import StringIO

import pandas as pd
import requests
import streamlit as st

from src.data.universes import HTTP_HEADERS, HTTP_TIMEOUT_SECONDS, ScrapeError

logger = logging.getLogger(__name__)

CURRENT_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
EARLIEST = pd.Timestamp("1990-01-01")


@dataclass(frozen=True)
class Membership:
    """``intervals``: ticker, name, start, end (NaT = still a member). ``info``: per ticker
    GICS sub-industry and SEC CIK (current members only)."""

    intervals: pd.DataFrame
    sub_industry: dict[str, str]
    cik: dict[str, int]

    def members(self, date: pd.Timestamp) -> list[str]:
        iv = self.intervals
        live = (iv["start"] <= date) & (iv["end"].isna() | (iv["end"] > date))
        return list(dict.fromkeys(iv.loc[live, "ticker"]))

    @property
    def tickers(self) -> list[str]:
        return list(dict.fromkeys(self.intervals["ticker"]))


def _yahoo(symbol: object) -> str | None:
    text = str(symbol or "").strip().upper()
    if not text or text in {"NAN", "—", "-"}:
        return None
    return text.replace(".", "-")


def _html_tables(url: str) -> list[pd.DataFrame]:
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return pd.read_html(StringIO(resp.text))
    except (requests.RequestException, ValueError) as exc:
        raise ScrapeError(f"Cannot read {url}: {exc}") from exc


def parse_current(table: pd.DataFrame) -> pd.DataFrame:
    """ticker, name, sub_industry, cik, added (from the current-members table)."""
    cols = {str(c).strip(): c for c in table.columns}
    need = {"Symbol", "Security", "GICS Sub-Industry", "CIK", "Date added"}
    if not need <= set(cols):
        raise ScrapeError(f"Unexpected S&P 500 table columns: {sorted(cols)}")
    out = pd.DataFrame(
        {
            "ticker": table[cols["Symbol"]].map(_yahoo),
            "name": table[cols["Security"]].astype(str),
            "sub_industry": table[cols["GICS Sub-Industry"]].astype(str),
            "cik": pd.to_numeric(table[cols["CIK"]], errors="coerce"),
            "added": pd.to_datetime(
                table[cols["Date added"]].astype(str).str[:10], errors="coerce"
            ),
        }
    )
    return out.dropna(subset=["ticker"]).reset_index(drop=True)


def parse_changes(table: pd.DataFrame) -> pd.DataFrame:
    """date, added, removed, removed_name (one row per dated change)."""
    if table.shape[1] < 5:
        raise ScrapeError("Unexpected S&P 500 changes table")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(table.iloc[:, 0].astype(str), errors="coerce"),
            "added": table.iloc[:, 1].map(_yahoo),
            "removed": table.iloc[:, 3].map(_yahoo),
            "removed_name": table.iloc[:, 4].astype(str),
        }
    )
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def build_intervals(current: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Membership intervals ``[start, end)`` per ticker (see the module docstring)."""
    rows = []
    for row in current.itertuples(index=False):
        start = row.added if pd.notna(row.added) else EARLIEST
        rows.append((row.ticker, row.name, start, pd.NaT))
    additions = changes.dropna(subset=["added"])
    for row in changes.dropna(subset=["removed"]).itertuples(index=False):
        earlier = additions[(additions["added"] == row.removed) & (additions["date"] < row.date)]
        start = earlier["date"].max() if not earlier.empty else EARLIEST
        rows.append((row.removed, row.removed_name, start, row.date))
    iv = pd.DataFrame(rows, columns=["ticker", "name", "start", "end"])
    iv = iv[iv["end"].isna() | (iv["end"] > iv["start"])]
    return iv.sort_values(["ticker", "start"]).reset_index(drop=True)


@st.cache_data(ttl=86400, show_spinner=False)
def sp500_membership() -> Membership:
    """Point-in-time S&P 500 membership (cached 24h). Raises :class:`ScrapeError`."""
    current_tables = _html_tables(CURRENT_URL)
    current = None
    for table in current_tables:
        try:
            current = parse_current(table)
            break
        except ScrapeError:
            continue
    if current is None or len(current) < 400:
        raise ScrapeError("S&P 500 members table not found")
    changes_tables = _html_tables(CHANGES_URL)
    changes = parse_changes(max(changes_tables, key=len))
    if len(changes) < 100:
        raise ScrapeError("S&P 500 changes table looks truncated")
    return Membership(
        intervals=build_intervals(current, changes),
        sub_industry=dict(zip(current["ticker"], current["sub_industry"], strict=True)),
        cik={
            t: int(c) for t, c in zip(current["ticker"], current["cik"], strict=True) if pd.notna(c)
        },
    )

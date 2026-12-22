"""Resilient extractors for yfinance financial statements and `info` dictionaries.

yfinance statements are DataFrames indexed by line-item label (e.g. "Total Revenue")
with one column per fiscal period, most recent period first. Labels vary across
companies, sectors and yfinance versions, so every extractor accepts a list of
candidate labels and returns the first non-empty match.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

# Common label aliases, most specific first.
REVENUE_KEYS = ("Total Revenue", "Operating Revenue", "TotalRevenue")
OPERATING_INCOME_KEYS = ("Operating Income", "EBIT", "OperatingIncome")
EBIT_KEYS = ("EBIT", "Operating Income", "OperatingIncome")
EBITDA_KEYS = ("EBITDA", "Normalized EBITDA")
NET_INCOME_KEYS = (
    "Net Income",
    "Net Income Common Stockholders",
    "Net Income From Continuing Operation Net Minority Interest",
    "NetIncome",
)
EQUITY_KEYS = ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest")
TOTAL_DEBT_KEYS = ("Total Debt",)
CASH_KEYS = (
    "Cash And Cash Equivalents",
    "Cash Cash Equivalents And Short Term Investments",
    "Cash Financial",
)
FREE_CASH_FLOW_KEYS = ("Free Cash Flow",)
OPERATING_CASH_FLOW_KEYS = ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
CAPEX_KEYS = ("Capital Expenditure", "Capital Expenditures")


def is_empty(df: pd.DataFrame | None) -> bool:
    """True when a statement is missing or has no rows/columns."""
    return df is None or df.empty


def get_row(df: pd.DataFrame | None, keys: Sequence[str]) -> pd.Series | None:
    """Return the first matching statement row as a float Series without NaNs.

    Handles duplicated index labels (keeps the first occurrence) and returns
    ``None`` when no candidate label yields at least one valid value.
    The original column order (most recent first) is preserved.
    """
    if is_empty(df):
        return None
    for key in keys:
        if key not in df.index:
            continue
        row = df.loc[key]
        if isinstance(row, pd.DataFrame):  # duplicated labels
            row = row.iloc[0]
        series = pd.to_numeric(row, errors="coerce").dropna()
        if not series.empty:
            return series.astype(float)
    return None


def latest_value(df: pd.DataFrame | None, keys: Sequence[str]) -> float:
    """Most recent valid value of a statement row, or ``np.nan``."""
    series = get_row(df, keys)
    if series is None:
        return np.nan
    return float(series.iloc[0])


def chronological(series: pd.Series) -> pd.Series:
    """Sort a statement row oldest -> newest, coercing the index to datetimes when possible."""
    out = series.copy()
    try:
        out.index = pd.to_datetime(out.index)
    except ValueError, TypeError:
        return out.iloc[::-1]
    return out.sort_index()


def free_cash_flow_series(cashflow: pd.DataFrame | None) -> pd.Series | None:
    """Annual Free Cash Flow, falling back to Operating Cash Flow + Capital Expenditure.

    CapEx is reported as a negative number by Yahoo, hence the addition.
    """
    fcf = get_row(cashflow, FREE_CASH_FLOW_KEYS)
    if fcf is not None:
        return fcf
    ocf = get_row(cashflow, OPERATING_CASH_FLOW_KEYS)
    capex = get_row(cashflow, CAPEX_KEYS)
    if ocf is None or capex is None:
        return None
    combined = (ocf + capex).dropna()
    return combined if not combined.empty else None


def safe_float(value: Any) -> float:
    """Convert to float, mapping ``None``, non-numeric and non-finite values to ``np.nan``."""
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        result = float(value)
    except TypeError, ValueError:
        return np.nan
    return result if math.isfinite(result) else np.nan


def info_float(info: Mapping[str, Any] | None, key: str) -> float:
    """Read a numeric field from a yfinance ``info`` dict, ``np.nan`` when absent/invalid."""
    if not info:
        return np.nan
    return safe_float(info.get(key))


# Matched against Yahoo's `industry` only: the `Financial Services` *sector* also contains
# capital-light businesses (Visa, Mastercard, MSCI, S&P Global) whose ROIC is meaningful.
FINANCIAL_INDUSTRY_HINTS = (
    "bank",
    "insurance",
    "asset management",
    "capital markets",
    "mortgage",
    "multi-sector holdings",  # GICS sub-industry of Berkshire Hathaway
)


def is_financial_company(info: Mapping[str, Any] | None) -> bool:
    """Heuristic: banks / insurers / asset managers, whose balance sheets distort ROIC & EBITDA."""
    if not info:
        return False
    industry = str(info.get("industry") or "").lower()
    return any(hint in industry for hint in FINANCIAL_INDUSTRY_HINTS)

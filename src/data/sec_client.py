"""SEC EDGAR client: historical US financial statements with their real filing dates.

The second approved non-Yahoo source (after FRED): Yahoo Finance keeps only ~4 fiscal years
of statements, too short to rebuild a point-in-time Quality Score. EDGAR's XBRL API is free
and needs no key, but the SEC requires every client to declare a name and contact e-mail in
the ``User-Agent`` header: it is read from ``SEC_USER_AGENT`` (environment, the git-ignored
dotenv file, or Streamlit secrets) and sent to sec.gov only. Without it, EDGAR is disabled
and callers fall back to Yahoo Finance.

Requests are throttled below the SEC's 10 requests/second limit and cached on disk
(``.cache/sec/``). Company facts are reduced to the concepts the app uses before caching.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

ENV_USER_AGENT = "SEC_USER_AGENT"
BASE_DATA = "https://data.sec.gov/api/xbrl"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CACHE_DIR = Path(
    os.getenv("SEC_CACHE_DIR") or Path(__file__).resolve().parents[2] / ".cache" / "sec"
)
TIMEOUT_SECONDS = 30
MIN_INTERVAL_SECONDS = 0.125  # 8 requests/s, below the SEC limit of 10
DAY = 86400
FACTS_TTL = 7 * DAY
TICKERS_TTL = 7 * DAY

# us-gaap concepts used to rebuild annual statements (see ``quality_history``).
CONCEPTS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
    "OperatingIncomeLoss",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    "InterestExpense",
    "InterestExpenseNonoperating",
    "InterestExpenseDebt",
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "DepreciationDepletionAndAmortization",
    "DepreciationAndAmortization",
    "DepreciationAmortizationAndAccretionNet",
    "Depreciation",
    "AmortizationOfIntangibleAssets",
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "Assets",
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "Cash",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "DebtCurrent",
    "ShortTermBorrowings",
    "CommercialPaper",
    "OperatingLeaseLiability",
    "OperatingLeaseLiabilityNoncurrent",
    "OperatingLeaseLiabilityCurrent",
    "FinanceLeaseLiability",
    "FinanceLeaseLiabilityNoncurrent",
    "FinanceLeaseLiabilityCurrent",
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
)
FACT_FIELDS = ("start", "end", "val", "accn", "form", "filed")


class SecError(RuntimeError):
    """EDGAR is not configured or a request failed."""


def user_agent() -> str | None:
    """``SEC_USER_AGENT`` from the environment / dotenv file / Streamlit secrets."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # pragma: no cover - python-dotenv is a dependency
        pass
    value = os.getenv(ENV_USER_AGENT, "").strip()
    if not value:
        try:
            import streamlit as st

            value = str(st.secrets.get(ENV_USER_AGENT, "")).strip()
        except FileNotFoundError, KeyError, AttributeError, RuntimeError:  # no secrets file
            value = ""
    return value or None


def is_configured() -> bool:
    return user_agent() is not None


_lock = threading.Lock()
_last_request = [0.0]
_session = requests.Session()


def _get_json(url: str) -> Any:
    agent = user_agent()
    if agent is None:
        raise SecError(f"{ENV_USER_AGENT} is not set: EDGAR is disabled")
    with _lock:  # throttle across threads
        wait = _last_request[0] + MIN_INTERVAL_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()
    for attempt in range(3):
        try:
            resp = _session.get(
                url,
                headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"},
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            if attempt == 2:
                raise SecError(f"EDGAR request failed: {exc}") from exc
            time.sleep(1.0 * (attempt + 1))
            continue
        if resp.status_code == 404:
            raise SecError(f"Not on EDGAR: {url}")
        if resp.status_code in (429, 503) and attempt < 2:
            time.sleep(2.0 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise SecError(f"EDGAR HTTP {resp.status_code} for {url}")
        return resp.json()
    raise SecError(f"EDGAR request failed: {url}")  # pragma: no cover


def _cached(name: str, ttl: float, fetch) -> Any:
    """JSON from ``CACHE_DIR/name`` when younger than ``ttl``, else ``fetch()`` (stored).
    A stale copy is served when the refresh fails."""
    path = CACHE_DIR / name
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        data = fetch()
    except SecError:
        if path.exists():
            logger.warning("EDGAR refresh failed, using the cached %s", name)
            return json.loads(path.read_text(encoding="utf-8"))
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)
    return data


def ticker_ciks() -> dict[str, int]:
    """Current ticker -> CIK map published by the SEC (Yahoo-style tickers: BRK-B)."""

    def fetch() -> dict[str, list]:
        raw = _get_json(TICKERS_URL)
        return {
            str(v["ticker"]).upper().replace(".", "-"): [int(v["cik_str"]), str(v["title"])]
            for v in raw.values()
        }

    data = _cached("company_tickers.json", TICKERS_TTL, fetch)
    return {t: int(v[0]) for t, v in data.items()}


def ticker_titles() -> dict[str, str]:
    data = _cached("company_tickers.json", TICKERS_TTL, lambda: {})
    return {t: str(v[1]) for t, v in data.items()}


def compact_facts(raw: dict[str, Any], concepts: Iterable[str] = CONCEPTS) -> dict[str, list]:
    """Keep only ``concepts`` (us-gaap, USD or shares units) and the fields the app reads."""
    gaap = raw.get("facts", {}).get("us-gaap", {})
    out: dict[str, list] = {}
    for concept in concepts:
        units = gaap.get(concept, {}).get("units", {})
        entries = units.get("USD") or units.get("shares") or []
        rows = [
            [e.get(f) for f in FACT_FIELDS]
            for e in entries
            if str(e.get("form", "")).startswith("10-K") or str(e.get("form", "")) == "10-Q"
        ]
        if rows:
            out[concept] = rows
    return out


def company_facts(cik: int) -> dict[str, list]:
    """Compact XBRL facts of one company: ``{concept: [[start, end, val, accn, form, filed]]}``
    (10-K and 10-Q filings only)."""
    url = f"{BASE_DATA}/companyfacts/CIK{int(cik):010d}.json"
    return _cached(f"facts_{int(cik)}.json", FACTS_TTL, lambda: compact_facts(_get_json(url)))


# Share counts, in order of preference: weighted diluted, weighted basic, cover-page count.
SHARE_SOURCES: tuple[tuple[str, str, bool], ...] = (
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", False),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", False),
    ("dei", "EntityCommonStockSharesOutstanding", True),
)


def shares_frame(
    taxonomy: str, concept: str, instant: bool, year: int, quarter: int | None, *, current_year: int
) -> dict[int, list]:
    """One share-count concept for every filer and a calendar period: a quarter (1-3, or
    1-4 for an ``instant`` concept) or a year (``quarter=None``, durations only).
    ``{cik: [end, shares]}``; closed years are cached for 90 days."""
    period = f"CY{year}" + (f"Q{quarter}" if quarter else "") + ("I" if instant else "")
    url = f"{BASE_DATA}/frames/{taxonomy}/{concept}/shares/{period}.json"

    def fetch() -> dict[str, list]:
        try:
            raw = _get_json(url)
        except SecError as exc:
            if "Not on EDGAR" in str(exc):
                return {}
            raise
        return {str(d["cik"]): [d["end"], float(d["val"])] for d in raw.get("data", [])}

    ttl = DAY if year >= current_year - 1 else 90 * DAY
    name = (
        f"shares_{period}.json"
        if concept == SHARE_SOURCES[0][1]
        else f"shares_{concept}_{period}.json"
    )
    data = _cached(name, ttl, fetch)
    return {int(k): v for k, v in data.items()}


def share_frames(first_year: int, current_year: int, on_step=None) -> list[list[dict[int, list]]]:
    """All share-count frames since ``first_year``, one list per :data:`SHARE_SOURCES` entry."""
    out = []
    for taxonomy, concept, instant in SHARE_SOURCES:
        quarters = (1, 2, 3, 4) if instant else (1, 2, 3, None)
        frames = []
        for year in range(first_year, current_year + 1):
            for q in quarters:
                if on_step:
                    on_step(f"SEC share counts {year}{f' Q{q}' if q else ''} ({concept})")
                frames.append(
                    shares_frame(taxonomy, concept, instant, year, q, current_year=current_year)
                )
        out.append(frames)
    return out

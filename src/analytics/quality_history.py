"""Point-in-time Quality Scores and the point-in-time S&P 100, for a backtest free of
hindsight bias.

* **Statements as they were known.** SEC EDGAR XBRL facts are replayed filing by filing
  (10-K only, in filing order): after each annual report, the app knows the fiscal years
  reported so far, with the values of the latest filing (restatements included). The
  snapshot becomes usable the day after its filing date. Without EDGAR (no
  ``SEC_USER_AGENT``, non-US stock), Yahoo Finance's ~4 annual statements are used and a
  fiscal year is assumed public ``yahoo_lag_days`` after its end.
* **Same formulas as the screener.** Each snapshot is turned into Yahoo-like statements and
  scored with :func:`src.analytics.quality.compute_quality` (annual figures only: the
  screener's trailing-twelve-month margins and EBITDA are not available in the past).
* **Point-in-time S&P 100** = the 100 largest S&P 500 members (by market cap = Yahoo
  monthly close x EDGAR diluted share count) at each month-end.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics import quality as q
from src.data.yf_client import FundamentalData

logger = logging.getLogger(__name__)

ANNUAL_DAYS = (340, 380)  # 52/53-week fiscal years included
MAX_YEARS = 5  # fiscal years kept per snapshot (earnings growth over ~4 years)
STALE_DAYS = 550  # no new annual report for 18 months: the score is unknown
SHARES_LAG_DAYS = 45  # a quarter's share count is public ~45 days after its end

METRIC_KEYS = (
    "quality_score",
    "roic_pct",
    "fcf_margin_pct",
    "operating_margin_pct",
    "net_margin_pct",
    "net_debt_to_ebitda",
    "earnings_growth_pct",
)

REVENUE = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
)
PRETAX = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
)
INTEREST = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt")
NET_INCOME = ("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic")
DNA = (
    "DepreciationDepletionAndAmortization",
    "DepreciationAndAmortization",
    "DepreciationAmortizationAndAccretionNet",
)
EQUITY = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
CASH = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "Cash",
)
OCF = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
CAPEX = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets")


# ---------------------------------------------------------------------------
# EDGAR facts -> annual statements as known after each 10-K
# ---------------------------------------------------------------------------


def _days(start: str | None, end: str) -> int | None:
    if not start:
        return None
    return (pd.Timestamp(end) - pd.Timestamp(start)).days


def replay_annual_filings(facts: Mapping[str, list]) -> list[tuple[pd.Timestamp, dict]]:
    """``[(filed, {fiscal_year_end: {concept: value}})]`` after each 10-K, oldest first.

    ``facts`` is :func:`src.data.sec_client.company_facts` output. Flows keep annual
    durations; balance-sheet instants are kept on fiscal year-ends. A later filing's value
    for the same concept and year replaces the earlier one (restatement)."""
    by_filing: dict[str, dict] = {}
    for concept, rows in facts.items():
        for start, end, val, accn, form, filed in rows:
            if not str(form).startswith("10-K") or str(form).endswith("/A") or val is None:
                continue
            days = _days(start, end)
            if days is not None and not ANNUAL_DAYS[0] <= days <= ANNUAL_DAYS[1]:
                continue
            entry = by_filing.setdefault(accn, {"filed": filed, "flows": [], "instants": []})
            target = entry["flows"] if days is not None else entry["instants"]
            target.append((concept, end, float(val)))
    state: dict[str, dict[str, float]] = {}
    snapshots = []
    for accn in sorted(by_filing, key=lambda a: (by_filing[a]["filed"], a)):
        entry = by_filing[accn]
        year_ends = {end for _, end, _ in entry["flows"]}
        if not year_ends:
            continue
        for concept, end, val in entry["flows"]:
            state.setdefault(end, {})[concept] = val
        for concept, end, val in entry["instants"]:
            if end in year_ends:
                state.setdefault(end, {})[concept] = val
        latest = max(year_ends)
        known = {e: dict(v) for e, v in state.items() if e <= latest}
        snapshots.append((pd.Timestamp(entry["filed"]), known))
    return snapshots


def _first(values: Mapping[str, float], concepts: Iterable[str]) -> float:
    for c in concepts:
        v = values.get(c)
        if v is not None and math.isfinite(v):
            return v
    return np.nan


def _sum_or_nan(*parts: float) -> float:
    vals = [p for p in parts if math.isfinite(p)]
    return float(sum(vals)) if vals else np.nan


def yahoo_rows(v: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """Map one fiscal year's us-gaap values onto the Yahoo statement rows the screener
    reads: ``{"income": {...}, "balance": {...}, "cashflow": {...}}``."""
    revenues = [v[c] for c in REVENUE if c in v and math.isfinite(v[c])]
    revenue = max(revenues) if revenues else np.nan
    op_income = _first(v, ("OperatingIncomeLoss",))
    pretax = _first(v, PRETAX)
    interest = _first(v, INTEREST)
    ebit = pretax + (abs(interest) if math.isfinite(interest) else 0.0)
    if not math.isfinite(ebit):
        ebit = op_income
    dna = _first(v, DNA)
    if not math.isfinite(dna):
        dna = _sum_or_nan(
            _first(v, ("Depreciation",)), _first(v, ("AmortizationOfIntangibleAssets",))
        )
    ltd = _first(v, ("LongTermDebt",))
    if not math.isfinite(ltd):
        ltd = _sum_or_nan(
            _first(v, ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations")),
            _first(
                v,
                (
                    "LongTermDebtCurrent",
                    "LongTermDebtAndCapitalLeaseObligationsCurrent",
                    "DebtCurrent",
                ),
            ),
        )
    short = _first(v, ("ShortTermBorrowings", "CommercialPaper"))
    op_lease = _first(v, ("OperatingLeaseLiability",))
    if not math.isfinite(op_lease):
        op_lease = _sum_or_nan(
            _first(v, ("OperatingLeaseLiabilityNoncurrent",)),
            _first(v, ("OperatingLeaseLiabilityCurrent",)),
        )
    fin_lease = _first(v, ("FinanceLeaseLiability",))
    if not math.isfinite(fin_lease):
        fin_lease = _sum_or_nan(
            _first(v, ("FinanceLeaseLiabilityNoncurrent",)),
            _first(v, ("FinanceLeaseLiabilityCurrent",)),
        )
    debt = _sum_or_nan(ltd, short, op_lease, fin_lease)
    ocf = _first(v, OCF)
    capex = _first(v, CAPEX)
    return {
        "income": {
            "Total Revenue": revenue,
            "Operating Income": op_income,
            "EBIT": ebit,
            "EBITDA": ebit + dna if math.isfinite(dna) else np.nan,
            "Net Income": _first(v, NET_INCOME),
        },
        "balance": {
            "Stockholders Equity": _first(v, EQUITY),
            "Total Debt": debt,
            "Cash And Cash Equivalents": _first(v, CASH),
            "Total Assets": _first(v, ("Assets",)),
        },
        "cashflow": {
            "Operating Cash Flow": ocf,
            "Capital Expenditure": -abs(capex) if math.isfinite(capex) else np.nan,
            "Free Cash Flow": ocf - abs(capex)
            if math.isfinite(ocf) and math.isfinite(capex)
            else np.nan,
        },
    }


def snapshot_fundamentals(
    ticker: str, years: Mapping[str, Mapping[str, float]], industry: str | None
) -> FundamentalData:
    """Yahoo-like :class:`FundamentalData` (latest year first) from ``{year_end: values}``."""
    ends = sorted(years, reverse=True)[:MAX_YEARS]
    tables: dict[str, dict] = {"income": {}, "balance": {}, "cashflow": {}}
    for end in ends:
        rows = yahoo_rows(years[end])
        for kind, values in rows.items():
            tables[kind][pd.Timestamp(end)] = values
    frames = {k: pd.DataFrame(v) for k, v in tables.items()}
    return FundamentalData(
        ticker=ticker,
        info={"industry": industry or ""},
        income_annual=frames["income"],
        balance_sheet=frames["balance"],
        cashflow=frames["cashflow"],
    )


def score_fundamentals(fd: FundamentalData) -> dict[str, float]:
    metrics = q.compute_quality(fd)
    return {
        "quality_score": metrics.quality_score,
        "roic_pct": metrics.roic_pct,
        "fcf_margin_pct": metrics.fcf_margin_pct,
        "operating_margin_pct": metrics.operating_margin_pct,
        "net_margin_pct": metrics.net_margin_pct,
        "net_debt_to_ebitda": metrics.net_debt_to_ebitda,
        "earnings_growth_pct": q.earnings_growth_pct(fd),
    }


def history_frame(rows: list[tuple[pd.Timestamp, pd.Timestamp, dict[str, float]]], source: str):
    """``[(available_from, fiscal_year_end, metrics)]`` -> DataFrame indexed by date."""
    if not rows:
        return pd.DataFrame(columns=[*METRIC_KEYS, "fiscal_year_end", "source"])
    df = pd.DataFrame(
        [{**m, "fiscal_year_end": fy, "source": source} for _, fy, m in rows],
        index=pd.DatetimeIndex([d for d, _, _ in rows], name="available"),
    )
    df = df.reindex(columns=[*METRIC_KEYS, "fiscal_year_end", "source"])
    return df[~df.index.duplicated(keep="last")].sort_index()


def edgar_history(ticker: str, facts: Mapping[str, list], industry: str | None) -> pd.DataFrame:
    """Point-in-time metrics after each 10-K (usable the day after the filing)."""
    rows = []
    for filed, years in replay_annual_filings(facts):
        fd = snapshot_fundamentals(ticker, years, industry)
        rows.append(
            (filed + pd.Timedelta(days=1), pd.Timestamp(max(years)), score_fundamentals(fd))
        )
    return history_frame(rows, "SEC EDGAR")


def yahoo_history(fd: FundamentalData, lag_days: int) -> pd.DataFrame:
    """Point-in-time metrics from Yahoo's annual statements, each fiscal year assumed
    public ``lag_days`` after its end."""
    industry = str(fd.info.get("industry") or "")
    ends = sorted(
        {pd.Timestamp(c) for df in (fd.income_annual, fd.balance_sheet) for c in df.columns}
    )
    rows = []
    for end in ends:

        def upto(df: pd.DataFrame, end=end) -> pd.DataFrame:
            if df.empty:
                return df
            keep = [c for c in df.columns if pd.Timestamp(c) <= end]
            return df[keep]

        snap = FundamentalData(
            ticker=fd.ticker,
            info={"industry": industry},
            income_annual=upto(fd.income_annual),
            balance_sheet=upto(fd.balance_sheet),
            cashflow=upto(fd.cashflow),
        )
        rows.append((end + pd.Timedelta(days=lag_days), end, score_fundamentals(snap)))
    return history_frame(rows, "Yahoo Finance")


def asof(history: pd.DataFrame, date: pd.Timestamp) -> pd.Series | None:
    """Latest snapshot usable on ``date`` (``None`` if none or older than 18 months)."""
    if history.empty:
        return None
    pos = history.index.searchsorted(date, side="right") - 1
    if pos < 0:
        return None
    row = history.iloc[pos]
    if (date - history.index[pos]).days > STALE_DAYS:
        return None
    return row


# ---------------------------------------------------------------------------
# Point-in-time S&P 100 (largest S&P 500 members by market cap)
# ---------------------------------------------------------------------------


NICE_SPLITS = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)


def split_adjust_shares(shares: pd.Series) -> pd.Series:
    """Bring a reported share count history onto today's split basis (Yahoo closes are
    split-adjusted). Walking back from the latest value, a jump close to a usual split ratio
    (2, 3, 4, 10, 1.5, ... or their inverse, within 8%) is treated as a split."""
    s = shares.dropna().sort_index()
    if len(s) < 2:
        return s
    values = s.to_numpy(dtype=float).copy()
    factor = 1.0
    out = values.copy()
    for i in range(len(values) - 2, -1, -1):
        ratio = values[i + 1] / values[i] if values[i] > 0 else 1.0
        for nice in NICE_SPLITS:
            if abs(ratio / nice - 1) < 0.08:
                factor *= nice
                break
            if abs(ratio * nice - 1) < 0.08:
                factor /= nice
                break
        out[i] = values[i] * factor
    return pd.Series(out, index=s.index)


def shares_history(frames: Iterable[Mapping[int, list]]) -> dict[int, pd.Series]:
    """Per CIK: diluted share count by period end (merged EDGAR frames), split-adjusted."""
    merged: dict[int, dict[pd.Timestamp, float]] = {}
    for frame in frames:
        for cik, (end, val) in frame.items():
            if val and val > 0:
                merged.setdefault(int(cik), {})[pd.Timestamp(end)] = float(val)
    return {cik: split_adjust_shares(pd.Series(v)) for cik, v in merged.items()}


def market_caps(
    monthly_close: pd.DataFrame, ticker_cik: Mapping[str, int], shares: Mapping[int, pd.Series]
) -> pd.DataFrame:
    """Month-end market cap per ticker: close x the latest share count public by then."""
    out = {}
    for ticker, cik in ticker_cik.items():
        if ticker not in monthly_close or cik not in shares:
            continue
        s = shares[cik].copy()
        s.index = s.index + pd.Timedelta(days=SHARES_LAG_DAYS)
        aligned = s.reindex(s.index.union(monthly_close.index)).ffill(limit=None)
        aligned = aligned.reindex(monthly_close.index)
        # A share count older than 15 months is too stale to rank a company.
        last_known = (
            pd.Series(s.index, index=s.index)
            .reindex(s.index.union(monthly_close.index))
            .ffill()
            .reindex(monthly_close.index)
        )
        fresh = (monthly_close.index - last_known).dt.days <= 460
        out[ticker] = (monthly_close[ticker] * aligned).where(fresh)
    return pd.DataFrame(out, index=monthly_close.index)


def top_by_market_cap(
    caps: pd.DataFrame,
    members: Callable[[pd.Timestamp], list[str]],
    ticker_cik: Mapping[str, int],
    n: int,
    prefer: Iterable[str] = (),
) -> dict[pd.Timestamp, list[str]]:
    """At each month-end: the ``n`` largest index members (one ticker per company)."""
    preferred = set(prefer)
    out = {}
    for date in caps.index:
        live = [t for t in members(date) if t in caps.columns]
        row = caps.loc[date, live].dropna()
        row = row[row > 0]
        if row.empty:
            continue
        order = sorted(row.index, key=lambda t: (-row[t], t not in preferred, t))
        seen, chosen = set(), []
        for t in order:
            cik = ticker_cik.get(t)
            if cik in seen:
                continue
            seen.add(cik)
            chosen.append(t)
            if len(chosen) == n:
                break
        out[date] = chosen
    return out


_WORD = re.compile(r"[a-z0-9]+")


def same_company(name_a: str, name_b: str) -> bool:
    """Loose name match (first significant word), to reject recycled tickers."""
    stop = {"the", "inc", "corp", "co", "company", "corporation", "group", "holdings"}
    a = [w for w in _WORD.findall(name_a.lower()) if w not in stop]
    b = [w for w in _WORD.findall(name_b.lower()) if w not in stop]
    return bool(a and b and a[0] == b[0])


# ---------------------------------------------------------------------------
# Daily eligibility: top N by Quality Score inside the universe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityRule:
    """Entry filters (``None`` = no filter) and the holding threshold."""

    top_n: int = 20
    min_quality_score: float = 60.0  # to enter the top N and to stay in the portfolio
    min_roic: float | None = None
    min_earnings_growth: float | None = None
    min_operating_margin: float | None = None
    min_net_margin: float | None = None
    min_fcf_margin: float | None = None
    max_net_debt_ebitda: float | None = None

    def admits(self, m: pd.Series) -> bool:
        def ok(key: str, bound: float | None, upper: bool = False) -> bool:
            if bound is None:
                return True
            v = m.get(key)
            if v is None or not np.isfinite(v):
                return False
            return v <= bound if upper else v >= bound

        score = m.get("quality_score")
        return (
            score is not None
            and np.isfinite(score)
            and score >= self.min_quality_score
            and ok("roic_pct", self.min_roic)
            and ok("earnings_growth_pct", self.min_earnings_growth)
            and ok("operating_margin_pct", self.min_operating_margin)
            and ok("net_margin_pct", self.min_net_margin)
            and ok("fcf_margin_pct", self.min_fcf_margin)
            and ok("net_debt_to_ebitda", self.max_net_debt_ebitda, upper=True)
        )

    def fails_hold(self, m: pd.Series | None) -> bool:
        """Sell: the score is known and below the threshold."""
        if m is None:
            return False
        score = m.get("quality_score")
        return score is not None and np.isfinite(score) and score < self.min_quality_score


def metrics_on_calendar(
    histories: Mapping[str, pd.DataFrame], calendar: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """``{metric: DataFrame(calendar x tickers)}`` of the snapshot known each day (NaN when
    none, or when the latest one is older than ``STALE_DAYS``)."""
    out: dict[str, dict[str, pd.Series]] = {k: {} for k in METRIC_KEYS}
    for ticker, hist in histories.items():
        if hist.empty:
            for k in METRIC_KEYS:
                out[k][ticker] = pd.Series(np.nan, index=calendar)
            continue
        pos = hist.index.searchsorted(calendar, side="right") - 1
        valid = pos >= 0
        age = np.where(
            valid, (calendar - hist.index[np.clip(pos, 0, None)]).days, np.iinfo(np.int64).max
        )
        fresh = valid & (age <= STALE_DAYS)
        for k in METRIC_KEYS:
            values = pd.to_numeric(hist[k], errors="coerce").to_numpy(dtype=float)
            picked = np.where(fresh, values[np.clip(pos, 0, None)], np.nan)
            out[k][ticker] = pd.Series(picked, index=calendar)
    return {k: pd.DataFrame(v, index=calendar) for k, v in out.items()}


def members_matrix(
    calendar: pd.DatetimeIndex,
    universe: Callable[[pd.Timestamp], Iterable[str]],
    tickers: list[str],
) -> pd.DataFrame:
    """Daily membership (``universe`` is evaluated once per month)."""
    out = pd.DataFrame(False, index=calendar, columns=tickers)
    months = calendar.to_period("M")
    for month in months.unique():
        rows = months == month
        live = [t for t in universe(calendar[rows][0]) if t in out.columns]
        if live:
            out.loc[rows, live] = True
    return out


def eligibility(
    calendar: pd.DatetimeIndex,
    histories: Mapping[str, pd.DataFrame],
    members: pd.DataFrame,
    rule: QualityRule,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily ``(buyable, sell)`` boolean frames over ``calendar``.

    ``buyable``: the stock is a universe member (``members``) admitted by ``rule`` and among
    the ``top_n`` of those by Quality Score, then ROIC, with the data known that day.
    ``sell``: its known Quality Score is below ``rule.min_quality_score``."""
    tickers = list(histories)
    m = metrics_on_calendar(histories, calendar)
    score = m["quality_score"].to_numpy()
    admitted = np.isfinite(score) & (score >= rule.min_quality_score)
    bounds = (
        ("roic_pct", rule.min_roic, False),
        ("earnings_growth_pct", rule.min_earnings_growth, False),
        ("operating_margin_pct", rule.min_operating_margin, False),
        ("net_margin_pct", rule.min_net_margin, False),
        ("fcf_margin_pct", rule.min_fcf_margin, False),
        ("net_debt_to_ebitda", rule.max_net_debt_ebitda, True),
    )
    for key, bound, upper in bounds:
        if bound is None:
            continue
        v = m[key].to_numpy()
        with np.errstate(invalid="ignore"):
            admitted &= np.isfinite(v) & ((v <= bound) if upper else (v >= bound))
    admitted &= members.reindex(index=calendar, columns=tickers).fillna(False).to_numpy(bool)
    roic = np.clip(np.nan_to_num(m["roic_pct"].to_numpy(), nan=-999.0), -999.0, 999.0)
    key = np.where(admitted, np.nan_to_num(score) * 1e4 + roic, -np.inf)
    buy = np.zeros_like(admitted)
    if tickers:
        n = min(rule.top_n, len(tickers))
        top = np.argsort(-key, axis=1, kind="stable")[:, :n]
        rows = np.arange(len(calendar))[:, None]
        buy[rows, top] = True
        buy &= admitted
    with np.errstate(invalid="ignore"):
        sell = np.isfinite(score) & (score < rule.min_quality_score)
    return (
        pd.DataFrame(buy, index=calendar, columns=tickers),
        pd.DataFrame(sell, index=calendar, columns=tickers),
    )

"""Quality Score: profitability, cash generation, pricing power and balance-sheet health.

Ported from the "Quality Score" cell of ``finance.ipynb`` with these documented changes:

* ROIC uses ``EBIT * 0.75 / (Equity + Total Debt - Cash)`` (the notebook's ROIC-history
  formula) for both the table and the chart, instead of the table's
  ``operatingCashflow / (Total Assets - Current Liabilities)``.
* Missing / undefined metrics are ``NaN`` (never ``0`` or a division by ``1``), and earn
  no points in the score.
* Net Margin (%) is added alongside Operating Margin (%).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.data import parsers
from src.data.yf_client import FundamentalData, fetch_fundamentals

NOPAT_TAX_FACTOR = 0.75  # NOPAT = EBIT * (1 - 25% notional tax), as in the notebook
MIN_IC_TO_EQUITY = 0.10  # invested capital below 10% of equity -> ROIC meaningless
MIN_IC_TO_ASSETS = 0.05  # near-zero IC relative to the balance sheet (negative-equity firms)

# Table column labels (single source of truth for UI and agent tools).
COL_TICKER = "Ticker"
COL_NAME = "Name"
COL_SECTOR = "Sector"
COL_SCORE = "Quality Score"
COL_ROIC = "ROIC (%)"
COL_FCF_MARGIN = "FCF Margin (%)"
COL_OP_MARGIN = "Operating Margin (%)"
COL_NET_MARGIN = "Net Margin (%)"
COL_MARGIN_TREND = "Margin Trend (pp)"
COL_NET_DEBT_EBITDA = "Net Debt / EBITDA"

TABLE_COLUMNS = [
    COL_TICKER,
    COL_NAME,
    COL_SECTOR,
    COL_SCORE,
    COL_ROIC,
    COL_FCF_MARGIN,
    COL_OP_MARGIN,
    COL_NET_MARGIN,
    COL_MARGIN_TREND,
    COL_NET_DEBT_EBITDA,
]


@dataclass(frozen=True)
class QualityMetrics:
    ticker: str
    name: str
    sector: str
    roic_pct: float
    fcf_margin_pct: float
    operating_margin_pct: float
    net_margin_pct: float
    margin_trend_pp: float
    net_debt_to_ebitda: float
    quality_score: float

    def to_row(self) -> dict[str, object]:
        return {
            COL_TICKER: self.ticker,
            COL_NAME: self.name,
            COL_SECTOR: self.sector,
            COL_SCORE: self.quality_score,
            COL_ROIC: self.roic_pct,
            COL_FCF_MARGIN: self.fcf_margin_pct,
            COL_OP_MARGIN: self.operating_margin_pct,
            COL_NET_MARGIN: self.net_margin_pct,
            COL_MARGIN_TREND: self.margin_trend_pp,
            COL_NET_DEBT_EBITDA: self.net_debt_to_ebitda,
        }

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------


def _ratio_pct(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return numerator / denominator * 100.0


def fcf_margin_pct(fd: FundamentalData) -> float:
    """Latest annual Free Cash Flow / Total Revenue of the same fiscal year."""
    fcf = parsers.free_cash_flow_series(fd.cashflow)
    revenue = parsers.get_row(fd.income_annual, parsers.REVENUE_KEYS)
    if fcf is None:
        return np.nan
    if revenue is not None and fcf.index[0] in revenue.index:
        return _ratio_pct(float(fcf.iloc[0]), float(revenue[fcf.index[0]]))
    return _ratio_pct(float(fcf.iloc[0]), parsers.info_float(fd.info, "totalRevenue"))


def operating_margin_pct(fd: FundamentalData) -> float:
    """``info['operatingMargins']`` with Operating Income / Total Revenue fallback."""
    value = parsers.info_float(fd.info, "operatingMargins")
    if np.isfinite(value):
        return value * 100.0
    return _ratio_pct(
        parsers.latest_value(fd.income_annual, parsers.OPERATING_INCOME_KEYS),
        parsers.latest_value(fd.income_annual, parsers.REVENUE_KEYS),
    )


def net_margin_pct(fd: FundamentalData) -> float:
    """``info['profitMargins']`` with Net Income / Total Revenue fallback."""
    value = parsers.info_float(fd.info, "profitMargins")
    if np.isfinite(value):
        return value * 100.0
    return _ratio_pct(
        parsers.latest_value(fd.income_annual, parsers.NET_INCOME_KEYS),
        parsers.latest_value(fd.income_annual, parsers.REVENUE_KEYS),
    )


def margin_trend_pp(income_quarterly: pd.DataFrame | None) -> float:
    """Latest quarterly operating margin minus the mean of the (up to) 3 previous quarters."""
    op_income = parsers.get_row(income_quarterly, parsers.OPERATING_INCOME_KEYS)
    revenue = parsers.get_row(income_quarterly, parsers.REVENUE_KEYS)
    if op_income is None or revenue is None:
        return np.nan
    # Series division aligns (and re-sorts) the two indexes, so order explicitly by date.
    margins = (op_income / revenue.where(revenue > 0)).dropna() * 100.0
    margins = parsers.chronological(margins).tail(4)  # 4 most recent quarters, oldest -> newest
    if len(margins) < 2:
        return np.nan
    return float(margins.iloc[-1] - margins.iloc[:-1].mean())


def roic_series(fd: FundamentalData) -> pd.Series:
    """Annual ROIC (%) per fiscal year-end, chronological. Undefined years are dropped.

    ROIC = EBIT * 0.75 / (Equity + Total Debt - Cash). A year is undefined when
    invested capital is <= 0, below 10% of positive equity, or below 5% of total
    assets (guards against 1000%+ outliers), or when the company is a bank/insurer.
    """
    if parsers.is_financial_company(fd.info):
        return pd.Series(dtype=float)
    ebit = parsers.get_row(fd.income_annual, parsers.EBIT_KEYS)
    equity = parsers.get_row(fd.balance_sheet, parsers.EQUITY_KEYS)
    if ebit is None or equity is None:
        return pd.Series(dtype=float)

    debt = parsers.get_row(fd.balance_sheet, parsers.TOTAL_DEBT_KEYS)
    cash = parsers.get_row(fd.balance_sheet, parsers.CASH_KEYS)
    assets = parsers.get_row(fd.balance_sheet, ("Total Assets",))

    idx = equity.index
    debt_a = debt.reindex(idx).fillna(0.0) if debt is not None else pd.Series(0.0, index=idx)
    cash_a = cash.reindex(idx).fillna(0.0) if cash is not None else pd.Series(0.0, index=idx)
    invested = equity + debt_a - cash_a

    valid = invested > 0
    valid &= ~((equity > 0) & (invested <= MIN_IC_TO_EQUITY * equity))
    if assets is not None:
        valid &= ~(invested < MIN_IC_TO_ASSETS * assets.reindex(idx))
    invested = invested.where(valid)

    roic = (ebit * NOPAT_TAX_FACTOR / invested * 100.0).replace([np.inf, -np.inf], np.nan)
    return parsers.chronological(roic.dropna())


def latest_roic_pct(fd: FundamentalData) -> float:
    series = roic_series(fd)
    return float(series.iloc[-1]) if not series.empty else np.nan


def net_debt_to_ebitda(fd: FundamentalData) -> float:
    """(Total Debt - Cash & Equivalents) / EBITDA; negative = net cash.

    ``NaN`` when EBITDA is missing or <= 0, cash is unavailable, or for banks/insurers
    (their debt is operating funding, not leverage).
    """
    if parsers.is_financial_company(fd.info):
        return np.nan
    ebitda = parsers.info_float(fd.info, "ebitda")
    if not np.isfinite(ebitda):
        ebitda = parsers.latest_value(fd.income_annual, parsers.EBITDA_KEYS)
    if not np.isfinite(ebitda) or ebitda <= 0:
        return np.nan
    cash = parsers.latest_value(fd.balance_sheet, parsers.CASH_KEYS)
    if not np.isfinite(cash):
        return np.nan
    debt = parsers.latest_value(fd.balance_sheet, parsers.TOTAL_DEBT_KEYS)
    debt = 0.0 if not np.isfinite(debt) else debt
    return (debt - cash) / ebitda


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def quality_score(
    roic_pct: float, fcf_margin: float, op_margin: float, net_debt_ebitda: float
) -> float:
    """Quality Score (0-100). ``NaN`` inputs earn no points (comparisons are False)."""
    score = 0.0
    # A. Profitability (ROIC): max 30
    if roic_pct > 25:
        score += 30
    elif roic_pct > 15:
        score += 20
    elif roic_pct > 8:
        score += 10
    # B. Cash generation (FCF margin): max 30
    if fcf_margin > 20:
        score += 30
    elif fcf_margin > 10:
        score += 15
    # C. Moat / pricing power (Operating margin): max 20
    if op_margin > 30:
        score += 20
    elif op_margin > 15:
        score += 10
    # D. Balance sheet (Net Debt / EBITDA): max 20
    if net_debt_ebitda < 0:
        score += 20
    elif net_debt_ebitda < 1.5:
        score += 10
    return float(np.clip(score, 0, 100))


def compute_quality(fd: FundamentalData) -> QualityMetrics:
    roic = latest_roic_pct(fd)
    fcf_m = fcf_margin_pct(fd)
    op_m = operating_margin_pct(fd)
    nd = net_debt_to_ebitda(fd)
    return QualityMetrics(
        ticker=fd.ticker,
        name=fd.name,
        sector=str(fd.info.get("sector") or "N/A"),
        roic_pct=roic,
        fcf_margin_pct=fcf_m,
        operating_margin_pct=op_m,
        net_margin_pct=net_margin_pct(fd),
        margin_trend_pp=margin_trend_pp(fd.income_quarterly),
        net_debt_to_ebitda=nd,
        quality_score=quality_score(roic, fcf_m, op_m, nd),
    )


def analyze_quality(ticker: str) -> QualityMetrics:
    """Fetch (cached) fundamentals and compute Quality metrics for one ticker."""
    return compute_quality(fetch_fundamentals(ticker))


def build_quality_table(
    metrics: list[QualityMetrics], names: dict[str, str] | None = None
) -> pd.DataFrame:
    """Assemble the screener table sorted by Quality Score (desc).

    ``names`` optionally overrides Yahoo short names with universe display names.
    """
    if not metrics:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    df = pd.DataFrame([m.to_row() for m in metrics], columns=TABLE_COLUMNS)
    if names:
        df[COL_NAME] = df[COL_TICKER].map(names).fillna(df[COL_NAME])
    return df.sort_values(COL_SCORE, ascending=False, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# User filter engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityFilters:
    """Screener filters; ``None`` disables a threshold. NaN values fail active thresholds."""

    min_quality_score: float | None = None
    min_roic: float | None = None
    min_net_margin: float | None = None
    min_operating_margin: float | None = None
    min_fcf_margin: float | None = None
    max_net_debt_ebitda: float | None = None
    include_na_debt: bool = True


def apply_quality_filters(df: pd.DataFrame, filters: QualityFilters) -> pd.DataFrame:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for column, threshold in (
        (COL_SCORE, filters.min_quality_score),
        (COL_ROIC, filters.min_roic),
        (COL_NET_MARGIN, filters.min_net_margin),
        (COL_OP_MARGIN, filters.min_operating_margin),
        (COL_FCF_MARGIN, filters.min_fcf_margin),
    ):
        if threshold is not None:
            mask &= df[column].ge(threshold).fillna(False).astype(bool)

    debt = df[COL_NET_DEBT_EBITDA]
    debt_ok = (
        debt.le(filters.max_net_debt_ebitda)
        if filters.max_net_debt_ebitda is not None
        else debt.notna()
    )
    debt_ok = debt_ok.fillna(False).astype(bool)
    if filters.include_na_debt:
        debt_ok |= debt.isna()
    mask &= debt_ok
    return df.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Drill-down chart data
# ---------------------------------------------------------------------------


def fcf_vs_net_income(fd: FundamentalData) -> pd.DataFrame:
    """Annual Free Cash Flow and Net Income by fiscal year (chronological)."""
    fcf = parsers.free_cash_flow_series(fd.cashflow)
    ni = parsers.get_row(fd.income_annual, parsers.NET_INCOME_KEYS)
    frame = pd.DataFrame(
        {
            "Free Cash Flow": parsers.chronological(fcf) if fcf is not None else pd.Series(),
            "Net Income": parsers.chronological(ni) if ni is not None else pd.Series(),
        }
    )
    return frame.dropna(how="all").sort_index()


def net_income_annual(fd: FundamentalData) -> pd.Series:
    ni = parsers.get_row(fd.income_annual, parsers.NET_INCOME_KEYS)
    return parsers.chronological(ni) if ni is not None else pd.Series(dtype=float)


def earnings_growth_pct(fd: FundamentalData) -> float:
    """Annualised growth of annual net income between the oldest and the latest fiscal year
    Yahoo provides (usually 4 years). ``NaN`` when fewer than two years are available or when
    either end is not positive (a growth rate from a loss is meaningless)."""
    ni = net_income_annual(fd).dropna()
    if len(ni) < 2:
        return np.nan
    first, last = float(ni.iloc[0]), float(ni.iloc[-1])
    if first <= 0 or last <= 0:
        return np.nan
    years = (
        (ni.index[-1] - ni.index[0]).days / 365.25
        if isinstance(ni.index, pd.DatetimeIndex)
        else len(ni) - 1
    )
    if years <= 0:
        return np.nan
    return float(((last / first) ** (1 / years) - 1) * 100)

import numpy as np
import pandas as pd
import pytest

from src.analytics import quality as q
from src.data.yf_client import FundamentalData

YEARS = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31"])
QUARTERS = pd.to_datetime(["2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31", "2024-12-31"])


def stmt(rows: dict[str, list[float | None]], cols=YEARS) -> pd.DataFrame:
    return pd.DataFrame(rows, index=cols).T


def make_fd(
    *,
    info: dict | None = None,
    income: dict | None = None,
    income_q: dict | None = None,
    balance: dict | None = None,
    cashflow: dict | None = None,
) -> FundamentalData:
    return FundamentalData(
        ticker="TEST",
        info=info or {"shortName": "Test Co", "sector": "Technology", "industry": "Software"},
        income_annual=stmt(income or {}),
        income_quarterly=stmt(income_q or {}, QUARTERS),
        balance_sheet=stmt(balance or {}),
        cashflow=stmt(cashflow or {}),
    )


# --- ROIC ------------------------------------------------------------------


def test_roic_nominal():
    fd = make_fd(
        income={"EBIT": [100.0, 80.0, 60.0]},
        balance={
            "Stockholders Equity": [300.0, 300.0, 300.0],
            "Total Debt": [100.0, 100.0, 100.0],
            "Cash And Cash Equivalents": [100.0, 100.0, 100.0],
        },
    )
    # 100 * 0.75 / (300 + 100 - 100) = 25%
    assert q.latest_roic_pct(fd) == pytest.approx(25.0)
    series = q.roic_series(fd)
    assert list(series.round(1)) == [15.0, 20.0, 25.0]  # chronological


@pytest.mark.parametrize(
    ("equity", "debt", "cash"),
    [
        (100.0, 0.0, 100.0),  # zero invested capital
        (100.0, 0.0, 150.0),  # negative invested capital
        (1000.0, 0.0, 950.0),  # IC = 5% of equity (<= 10%)
        (-50.0, 60.0, 0.0),  # negative equity, IC = 10 tiny vs total assets
    ],
)
def test_roic_nan_for_degenerate_invested_capital(equity, debt, cash):
    fd = make_fd(
        income={"EBIT": [100.0, 100.0, 100.0]},
        balance={
            "Stockholders Equity": [equity] * 3,
            "Total Debt": [debt] * 3,
            "Cash And Cash Equivalents": [cash] * 3,
            "Total Assets": [1000.0] * 3,
        },
    )
    assert np.isnan(q.latest_roic_pct(fd))


def test_roic_nan_for_financial_companies():
    fd = make_fd(
        info={"industry": "Insurance - Diversified"},
        income={"EBIT": [100.0, 100.0, 100.0]},
        balance={"Stockholders Equity": [300.0] * 3},
    )
    assert np.isnan(q.latest_roic_pct(fd))


def test_roic_missing_debt_and_cash_treated_as_zero():
    fd = make_fd(income={"EBIT": [40.0] * 3}, balance={"Stockholders Equity": [100.0] * 3})
    assert q.latest_roic_pct(fd) == pytest.approx(30.0)


# --- Net Debt / EBITDA -------------------------------------------------------


def test_net_debt_ebitda_net_cash_is_negative():
    fd = make_fd(
        info={"ebitda": 100.0, "industry": "Software"},
        balance={"Total Debt": [50.0] * 3, "Cash And Cash Equivalents": [250.0] * 3},
    )
    assert q.net_debt_to_ebitda(fd) == pytest.approx(-2.0)


@pytest.mark.parametrize("ebitda", [None, 0.0, -10.0])
def test_net_debt_ebitda_nan_when_ebitda_missing_or_non_positive(ebitda):
    fd = make_fd(
        info={"ebitda": ebitda, "industry": "Software"},
        balance={"Total Debt": [50.0] * 3, "Cash And Cash Equivalents": [10.0] * 3},
    )
    assert np.isnan(q.net_debt_to_ebitda(fd))


def test_net_debt_ebitda_statement_fallback():
    fd = make_fd(
        info={"industry": "Software"},
        income={"EBITDA": [20.0] * 3},
        balance={"Total Debt": [50.0] * 3, "Cash And Cash Equivalents": [10.0] * 3},
    )
    assert q.net_debt_to_ebitda(fd) == pytest.approx(2.0)


def test_net_debt_ebitda_nan_for_banks():
    fd = make_fd(
        info={"ebitda": 100.0, "industry": "Banks - Diversified"},
        balance={"Total Debt": [50.0] * 3, "Cash And Cash Equivalents": [10.0] * 3},
    )
    assert np.isnan(q.net_debt_to_ebitda(fd))


# --- Margins -----------------------------------------------------------------


def test_fcf_margin_uses_same_fiscal_year_and_ocf_capex_fallback():
    fd = make_fd(
        income={"Total Revenue": [1000.0, 800.0, 600.0]},
        cashflow={"Operating Cash Flow": [300.0, 200.0, 100.0], "Capital Expenditure": [-50.0] * 3},
    )
    assert q.fcf_margin_pct(fd) == pytest.approx(25.0)


def test_operating_and_net_margin_info_then_fallback():
    fd = make_fd(info={"operatingMargins": 0.32, "profitMargins": 0.2})
    assert q.operating_margin_pct(fd) == pytest.approx(32.0)
    assert q.net_margin_pct(fd) == pytest.approx(20.0)
    fd2 = make_fd(
        income={
            "Total Revenue": [200.0] * 3,
            "Operating Income": [50.0] * 3,
            "Net Income": [30.0] * 3,
        }
    )
    assert q.operating_margin_pct(fd2) == pytest.approx(25.0)
    assert q.net_margin_pct(fd2) == pytest.approx(15.0)


def test_margin_trend_latest_minus_previous_three():
    # margins newest -> oldest: 30, 20, 20, 20, (10 ignored)
    income_q = {
        "Operating Income": [30.0, 20.0, 20.0, 20.0, 10.0],
        "Total Revenue": [100.0] * 5,
    }
    assert q.margin_trend_pp(stmt(income_q, QUARTERS)) == pytest.approx(10.0)


def test_margin_trend_with_misaligned_quarters_uses_most_recent():
    # Latest quarter has revenue but no operating income yet (seen live on MU): the trend must
    # use the 4 most recent *complete* quarters, not the oldest ones after index alignment.
    cols = pd.to_datetime(
        ["2026-11-30", "2026-08-31", "2026-05-31", "2026-02-28", "2025-11-30", "2025-08-31"]
    )
    income_q = pd.DataFrame(
        {
            "Total Revenue": [100.0, 100.0, 100.0, 100.0, 100.0, None],
            "Operating Income": [None, 80.0, 80.0, 65.0, 50.0, 10.0],
        },
        index=cols,
    ).T
    # latest complete = 80; previous three = 80, 65, 50 -> mean 65 -> +15 pp
    assert q.margin_trend_pp(income_q) == pytest.approx(15.0)


def test_margin_trend_nan_without_data():
    assert np.isnan(q.margin_trend_pp(pd.DataFrame()))


# --- Score & filters -----------------------------------------------------------


@pytest.mark.parametrize(
    ("roic", "fcf", "op", "nd", "expected"),
    [
        (30, 25, 35, -1, 100),
        (20, 15, 20, 1.0, 55),
        (10, 5, 10, 2.0, 10),
        (8, 10, 15, 1.5, 0),  # all thresholds are strict
        (np.nan, np.nan, np.nan, np.nan, 0),  # missing metrics earn nothing
    ],
)
def test_quality_score_rules(roic, fcf, op, nd, expected):
    assert q.quality_score(roic, fcf, op, nd) == expected


def _table() -> pd.DataFrame:
    rows = [
        ("A", 80, 30, 25, 20, 35, -1.0),
        ("B", 50, 12, 15, 8, 18, 2.5),
        ("C", 40, np.nan, 10, 12, 20, np.nan),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            q.COL_TICKER,
            q.COL_SCORE,
            q.COL_ROIC,
            q.COL_FCF_MARGIN,
            q.COL_NET_MARGIN,
            q.COL_OP_MARGIN,
            q.COL_NET_DEBT_EBITDA,
        ],
    )


def test_filters_disabled_keep_everything():
    assert len(q.apply_quality_filters(_table(), q.QualityFilters())) == 3


def test_filters_min_thresholds_drop_nan():
    out = q.apply_quality_filters(_table(), q.QualityFilters(min_roic=10))
    assert list(out[q.COL_TICKER]) == ["A", "B"]


def test_filters_max_debt_and_na_toggle():
    keep_na = q.apply_quality_filters(_table(), q.QualityFilters(max_net_debt_ebitda=1.5))
    assert list(keep_na[q.COL_TICKER]) == ["A", "C"]
    drop_na = q.apply_quality_filters(
        _table(), q.QualityFilters(max_net_debt_ebitda=1.5, include_na_debt=False)
    )
    assert list(drop_na[q.COL_TICKER]) == ["A"]
    only_na_hidden = q.apply_quality_filters(_table(), q.QualityFilters(include_na_debt=False))
    assert list(only_na_hidden[q.COL_TICKER]) == ["A", "B"]


def test_build_quality_table_sorted_and_named():
    fd_good = make_fd(
        info={"operatingMargins": 0.4, "industry": "Software", "shortName": "Good"},
    )
    m_good = q.compute_quality(fd_good)
    m_bad = q.compute_quality(make_fd())
    df = q.build_quality_table([m_bad, m_good], names={"TEST": "Display Name"})
    assert df[q.COL_SCORE].is_monotonic_decreasing
    assert (df[q.COL_NAME] == "Display Name").all()
    assert list(df.columns) == q.TABLE_COLUMNS

import numpy as np
import pandas as pd
import pytest

from src.data import parsers

DATES = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31"])


def _statement(rows: dict[str, list[float | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=DATES).T


def test_get_row_first_matching_key_and_drops_nan():
    df = _statement({"EBIT": [10.0, None, 8.0], "Operating Income": [1.0, 2.0, 3.0]})
    row = parsers.get_row(df, ["EBIT", "Operating Income"])
    assert row is not None
    assert list(row.values) == [10.0, 8.0]


def test_get_row_skips_all_nan_candidate():
    df = _statement({"EBIT": [None, None, None], "Operating Income": [1.0, 2.0, 3.0]})
    row = parsers.get_row(df, ["EBIT", "Operating Income"])
    assert row is not None and row.iloc[0] == 1.0


def test_get_row_handles_duplicate_labels():
    df = pd.DataFrame([[1.0, 2.0], [9.0, 9.0]], index=["Total Debt", "Total Debt"])
    row = parsers.get_row(df, ["Total Debt"])
    assert row is not None and list(row.values) == [1.0, 2.0]


@pytest.mark.parametrize("df", [None, pd.DataFrame()])
def test_get_row_empty_inputs(df):
    assert parsers.get_row(df, ["EBIT"]) is None
    assert np.isnan(parsers.latest_value(df, ["EBIT"]))


def test_chronological_sorts_oldest_first():
    series = pd.Series([3.0, 2.0, 1.0], index=DATES)
    assert list(parsers.chronological(series).values) == [1.0, 2.0, 3.0]


def test_free_cash_flow_fallback_to_ocf_plus_capex():
    cf = _statement(
        {"Operating Cash Flow": [100.0, 90.0, 80.0], "Capital Expenditure": [-30.0, -20.0, -10.0]}
    )
    fcf = parsers.free_cash_flow_series(cf)
    assert fcf is not None
    assert list(fcf.values) == [70.0, 70.0, 70.0]


def test_free_cash_flow_prefers_reported_row():
    cf = _statement({"Free Cash Flow": [5.0, 4.0, 3.0], "Operating Cash Flow": [100.0, 90.0, 80.0]})
    fcf = parsers.free_cash_flow_series(cf)
    assert fcf is not None and fcf.iloc[0] == 5.0


def test_free_cash_flow_missing():
    assert (
        parsers.free_cash_flow_series(_statement({"Operating Cash Flow": [1.0, 2.0, 3.0]})) is None
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1.0),
        ("2.5", 2.5),
        (None, np.nan),
        ("Infinity", np.nan),
        (float("nan"), np.nan),
        (True, np.nan),
        ("abc", np.nan),
    ],
)
def test_safe_float(value, expected):
    result = parsers.safe_float(value)
    if np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == expected


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({"sector": "Financial Services", "industry": "Banks - Diversified"}, True),
        ({"sector": "Financial Services", "industry": "Insurance - Diversified"}, True),
        ({"sector": "Financial Services", "industry": "Asset Management"}, True),
        (
            {"sector": "Financial Services", "industry": "Credit Services"},
            False,
        ),  # Visa / Mastercard
        ({"sector": "Financial Services", "industry": "Financial Data & Stock Exchanges"}, False),
        ({"sector": "Technology", "industry": "Semiconductors"}, False),
        ({}, False),
    ],
)
def test_is_financial_company(info, expected):
    assert parsers.is_financial_company(info) is expected

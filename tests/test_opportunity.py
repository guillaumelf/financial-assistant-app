import numpy as np
import pandas as pd
import pytest

from src.analytics import opportunity as op
from src.data.yf_client import FundamentalData


def series(values, start="2020-01-01") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


# --- Regression channel ----------------------------------------------------


def test_regression_zscore_math():
    # Line 100 + i with alternating +/-1 residuals, then a last point 3 above the line.
    n = 200
    base = 100 + np.arange(n, dtype=float)
    noise = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    y = base + noise
    channel = op.fit_regression_channel(series(y))
    resid = y - channel.fitted.to_numpy()
    expected_z = resid[-1] / np.std(resid)
    assert channel.z_score == pytest.approx(expected_z)
    assert channel.slope == pytest.approx(1.0, abs=0.01)


def test_regression_zscore_nan_on_perfect_fit():
    channel = op.fit_regression_channel(series(np.linspace(10, 20, 100)))
    assert np.isnan(channel.z_score)


def test_regression_cagr_on_linear_doubling():
    # Fitted value doubles over exactly 2 years (504 trading days) -> CAGR = sqrt(2) - 1.
    y = np.linspace(100, 200, 504)
    channel = op.fit_regression_channel(series(y))
    assert channel.cagr_pct == pytest.approx((np.sqrt(2) - 1) * 100, rel=1e-3)


def test_regression_cagr_negative_start_falls_back_to_first_price():
    y = np.concatenate([[5.0], np.linspace(-50, 300, 299)])
    y[1:] = np.abs(y[1:]) + 1  # prices positive, but the fitted line can start below zero
    channel = op.fit_regression_channel(series(y))
    assert np.isfinite(channel.cagr_pct)


def test_bands_are_symmetric():
    y = 100 + np.arange(100) + np.sin(np.arange(100))
    bands = op.fit_regression_channel(series(y)).bands()
    mid = bands["Trend"]
    assert np.allclose(bands["Upper 2 Std"] - mid, mid - bands["Lower 2 Std"])
    assert np.allclose(bands["Upper 2 Std"] - mid, 2 * (bands["Upper 1 Std"] - mid))


def test_channel_view_ma200_uses_full_history():
    hist = pd.DataFrame({"Close": series(np.linspace(50, 150, 1000))})
    view = op.channel_view(hist, "6mo")
    assert view.frame["MA200"].notna().all()
    assert len(view.frame) < 140


def test_slice_period_rejects_unknown():
    with pytest.raises(ValueError):
        op.slice_period(series([1, 2, 3]), "7w")


# --- Indicators --------------------------------------------------------------


def test_rsi_bounds():
    assert op.rsi(series(np.arange(30))) == 100.0
    assert op.rsi(series(np.arange(30)[::-1])) == pytest.approx(0.0)
    assert op.rsi(series([1.0] * 30)) == 50.0


def test_sharpe_zero_volatility_is_zero():
    assert op.sharpe_ratio(series([10.0] * 50)) == 0.0


def test_sharpe_sign():
    rng = np.random.default_rng(0)
    up = 100 * np.cumprod(1 + rng.normal(0.002, 0.01, 750))
    down = 100 * np.cumprod(1 + rng.normal(-0.002, 0.01, 750))
    assert op.sharpe_ratio(series(up)) > 0.4
    assert op.sharpe_ratio(series(down)) < 0


@pytest.mark.parametrize(
    ("raw", "expected"), [(0.8, 0.8), (None, 1.5), (-0.5, 1.5), (7.85, 1.5), ("x", 1.5)]
)
def test_clean_peg(raw, expected):
    assert op.clean_peg(raw) == expected


def test_eps_in_quote_currency_when_currencies_differ():
    info = {
        "trailingEps": 250000.0,  # KRW
        "currentPrice": 900.0,  # EUR
        "trailingPE": 6.0,
        "currency": "EUR",
        "financialCurrency": "KRW",
    }
    assert op.eps_in_quote_currency(info) == pytest.approx(150.0)
    assert np.isnan(op.eps_in_quote_currency({"trailingEps": -1.0}))


YOY_COLS = pd.to_datetime(["2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31", "2024-12-31"])


def test_yoy_growth_quarterly_and_negative_base():
    inc_q = pd.DataFrame({"Net Income": [120.0, 0, 0, 0, 100.0]}, index=YOY_COLS).T
    assert op.yoy_net_income_growth_pct(inc_q, None) == pytest.approx(20.0)
    # Loss -> profit must be positive growth (abs base); notebook gave -150%.
    inc_q_neg = pd.DataFrame({"Net Income": [5.0, 0, 0, 0, -10.0]}, index=YOY_COLS).T
    assert op.yoy_net_income_growth_pct(inc_q_neg, None) == pytest.approx(150.0)


def test_yoy_growth_annual_fallback_and_zero_base():
    years = pd.to_datetime(["2025-12-31", "2024-12-31"])
    annual = pd.DataFrame({"Net Income": [90.0, 100.0]}, index=years).T
    assert op.yoy_net_income_growth_pct(pd.DataFrame(), annual) == pytest.approx(-10.0)
    zero = pd.DataFrame({"Net Income": [90.0, 0.0]}, index=years).T
    assert np.isnan(op.yoy_net_income_growth_pct(None, zero))


# --- Score rules ---------------------------------------------------------------


def inputs(**overrides) -> op.ScoreInputs:
    base = dict(
        peg=1.5,
        z_score_3y=0.5,
        pe_trailing=20.0,
        pe_forward=18.0,
        pe_median_3y=20.0,
        pe_median_5y=20.0,
        upside_pct=20.0,
        hist_growth_3y_pct=10.0,
        rsi_14=50.0,
        sharpe_3y=1.0,
        slope_3y=1.0,
    )
    base.update(overrides)
    return op.ScoreInputs(**base)


def test_score_nominal():
    # PE 3y +20, PE 5y +10 -> valuation 30; potential = (28 + 60) / 2 = 44 -> 74
    assert op.opportunity_score(inputs()) == pytest.approx(74.0)


def test_peg_bonus_by_zscore():
    assert op.peg_score(0.8, -0.5) == 30
    assert op.peg_score(0.8, 0.5) == 20
    assert op.peg_score(0.8, 1.5) == 10
    assert op.peg_score(0.8, 2.5) == 0
    assert op.peg_score(1.5, -1.0) == 0


def test_fix1_peg_above_2_penalty_applied():
    assert op.peg_score(2.5, -1.0) == -30


def test_fix2_5y_score_uses_5y_median():
    # trailing 30 vs 3y median 20 and 5y median 40: 5y component must be +10 (cheap vs 5y).
    assert op.pe_history_scores(30.0, 20.0, 20.0, 40.0) == (pytest.approx(-10.0), 10.0)


def test_fix3_missing_or_negative_pe_get_minimum_pe_scores():
    assert op._pe_distance_score(np.nan, 20.0, 20) == -20
    assert op._pe_distance_score(18.0, np.nan, 10) == -10
    assert op._pe_distance_score(-5.0, 20.0, 20) == -20


def test_rule10_historical_scores_use_trailing_pe():
    # Forward 18 is cheap vs median 20, but trailing 40 is 2x the median -> minimum scores.
    assert op.pe_history_scores(40.0, 18.0, 20.0, 20.0) == (-20.0, -10.0)
    # Trailing within 1 point of the medians -> full points even if forward is higher.
    assert op.pe_history_scores(20.5, 25.0, 20.0, 20.0) == (20.0, 10.0)


@pytest.mark.parametrize("fwd", [14.99, 8.0, 0.5])
def test_rule10_forward_below_15_bypasses_history(fwd):
    # Expensive trailing vs history, missing trailing, or missing medians: all bypassed.
    assert op.pe_history_scores(60.0, fwd, 20.0, 20.0) == (20.0, 10.0)
    assert op.pe_history_scores(np.nan, fwd, np.nan, np.nan) == (20.0, 10.0)


@pytest.mark.parametrize("fwd", [15.0, -5.0, np.nan])
def test_rule10_no_bypass_at_15_or_for_invalid_forward(fwd):
    # fix #5 still holds: a negative forward P/E (expected losses) never triggers the bypass.
    assert op.pe_history_scores(60.0, fwd, 20.0, 20.0) == (-20.0, -10.0)


def test_rule10_bypass_in_full_score():
    # Trailing 40 vs median 20 -> P/E scores -20 / -10; valuation = max(PEG 0, -30) = 0.
    # Potential = 44; bubble uses min(trailing, forward) = 25 < 30 -> no malus -> 44.
    expensive = inputs(pe_trailing=40.0, pe_forward=25.0)
    assert op.opportunity_score(expensive) == pytest.approx(44.0)
    # Forward 12 bypasses history -> +30 -> 74 (min P/E 12, no bubble malus).
    bypassed = inputs(pe_trailing=40.0, pe_forward=12.0)
    assert op.opportunity_score(bypassed) == pytest.approx(74.0)


@pytest.mark.parametrize(
    ("trail", "fwd", "mult"),
    [
        (20, 25, 1.0),
        (35, 30, 0.7),
        (60, 50, 0.2),
        (80, 55, 0.2),
        (np.nan, 45, 0.7),
        (np.nan, np.nan, 1.0),
    ],
)
def test_bubble_multiplier(trail, fwd, mult):
    assert op.bubble_multiplier(trail, fwd) == mult


def test_rsi_and_sharpe_penalties():
    assert op.opportunity_score(inputs(rsi_14=75)) == pytest.approx(74 * 0.8)
    assert op.opportunity_score(inputs(rsi_14=25)) == pytest.approx(74 * 0.8)
    assert op.opportunity_score(inputs(sharpe_3y=0.1)) == pytest.approx(64.0)


def test_downtrend_penalty():
    assert op.opportunity_score(inputs(slope_3y=-0.1)) == pytest.approx(74 * 0.2)


def test_fix8_score_clipped_to_zero():
    s = inputs(pe_forward=np.nan, upside_pct=-50, hist_growth_3y_pct=-20, sharpe_3y=0.0)
    assert op.opportunity_score(s) == 0.0


def test_score_capped_at_100():
    s = inputs(peg=0.5, z_score_3y=-1, upside_pct=200, hist_growth_3y_pct=50)
    assert op.opportunity_score(s) == 100.0


# --- End-to-end on synthetic data ----------------------------------------------


def annual_eps(values_by_date: dict[str, float]) -> pd.DataFrame:
    """Income statement (most recent first) with a Diluted EPS row."""
    dates = sorted(values_by_date, reverse=True)
    return pd.DataFrame(
        {"Diluted EPS": [values_by_date[d] for d in dates]}, index=pd.to_datetime(dates)
    ).T


# --- True historical P/E (rule #11) --------------------------------------------


def test_ttm_eps_history_annual_and_quarterly_sums():
    annual = annual_eps({"2023-12-31": 4.0, "2024-12-31": 5.0})
    quarters = pd.to_datetime(
        ["2025-06-30", "2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30"]
    )
    quarterly = pd.DataFrame({"Diluted EPS": [2.0, 1.5, 1.5, 1.0, 1.0]}, index=quarters).T
    ttm = op.ttm_eps_history(annual, quarterly)
    assert ttm[pd.Timestamp("2023-12-31")] == 4.0
    assert ttm[pd.Timestamp("2024-12-31")] == pytest.approx(5.0)  # annual (only 3 quarters to date)
    assert ttm[pd.Timestamp("2025-03-31")] == pytest.approx(5.0)  # 1.0+1.0+1.5+1.5
    assert ttm[pd.Timestamp("2025-06-30")] == pytest.approx(6.0)  # 1.0+1.5+1.5+2.0
    assert ttm.index.is_monotonic_increasing


def test_ttm_eps_history_skips_windows_with_missing_quarter():
    quarters = pd.to_datetime(["2025-06-30", "2025-03-31", "2024-09-30", "2024-06-30"])
    quarterly = pd.DataFrame({"Diluted EPS": [1.0, 1.0, 1.0, 1.0]}, index=quarters).T
    assert op.ttm_eps_history(None, quarterly).empty  # Q4 2024 missing -> span too long


def test_ttm_eps_history_net_income_over_shares_fallback():
    dates = pd.to_datetime(["2024-12-31", "2023-12-31"])
    stmt = pd.DataFrame(
        {"Net Income": [200.0, 100.0], "Diluted Average Shares": [100.0, 100.0]}, index=dates
    ).T
    assert list(op.ttm_eps_history(stmt, None)) == [1.0, 2.0]


def test_historical_pe_uses_eps_known_at_each_date():
    close = series([100.0] * 520, start="2022-01-03")  # constant price, ~2 years
    annual = annual_eps({"2021-12-31": 5.0, "2022-12-30": 10.0})
    pe = op.historical_pe_series(close, {}, annual, None)
    assert pe.loc[:"2022-12-29"].eq(20.0).all()  # price / 5
    assert pe.loc["2022-12-30":].eq(10.0).all()  # price / 10 after the next fiscal year-end


def test_historical_pe_excludes_negative_eps_and_dates_before_first_point():
    close = series([50.0] * 520, start="2022-01-03")
    annual = annual_eps({"2022-06-30": -2.0, "2023-06-30": 5.0})
    pe = op.historical_pe_series(close, {}, annual, None)
    assert pe.loc[:"2023-06-29"].isna().all()  # before first EPS, then loss-making year
    assert pe.loc["2023-06-30":].eq(10.0).all()


def test_historical_pe_currency_factor_calibrated_on_trailing_pe():
    # Reports in KRW (TTM 300 000), quoted in EUR at 900 with trailing P/E 6 -> EPS 150 EUR.
    info = {
        "currency": "EUR",
        "financialCurrency": "KRW",
        "currentPrice": 900.0,
        "trailingPE": 6.0,
    }
    annual = annual_eps({"2022-12-30": 150000.0, "2023-12-29": 300000.0})
    ttm = op.ttm_eps_history(annual, None)
    assert op.eps_currency_factor(info, ttm) == pytest.approx(150.0 / 300000.0)
    close = series([900.0] * 400, start="2023-01-02")
    pe = op.historical_pe_series(close, info, annual, None)
    assert pe.loc["2023-12-29":].iloc[-1] == pytest.approx(6.0)  # matches trailing P/E today
    assert pe.loc[:"2023-12-28"].iloc[-1] == pytest.approx(12.0)  # half the EPS a year earlier


def test_historical_pe_unknown_factor_gives_nan():
    info = {"currency": "EUR", "financialCurrency": "KRW"}  # no price / trailing P/E
    close = series([10.0] * 50)
    pe = op.historical_pe_series(close, info, annual_eps({"2019-12-31": 1.0}), None)
    assert pe.isna().all()


def test_compute_opportunity_end_to_end():
    rng = np.random.default_rng(1)
    prices = 100 * np.cumprod(1 + rng.normal(0.0008, 0.01, 1260))
    hist = pd.DataFrame({"Close": series(prices)})  # 2020-01 .. 2024-10
    fd = FundamentalData(
        ticker="SYN",
        info={
            "shortName": "Synthetic",
            "pegRatio": None,
            "trailingPE": 20.0,
            "forwardPE": 18.0,
            "currency": "USD",
            "financialCurrency": "USD",
        },
        income_annual=annual_eps(
            {"2019-12-31": 4.0, "2020-12-31": 5.0, "2021-12-31": 6.0, "2022-12-30": 7.0}
        ),
    )
    m = op.compute_opportunity(fd, hist)
    assert m.peg == 1.5
    assert 0 <= m.opportunity_score <= 100
    assert m.trend in {op.UPTREND_LABEL, op.DOWNTREND_LABEL}
    assert np.isfinite(m.pe_median_3y) and np.isfinite(m.pe_median_5y)
    assert m.pe_median_3y != m.pe_median_5y
    assert m.pe_history_years == pytest.approx(1260 / 252, abs=0.05)


def test_compute_opportunity_negative_eps_gives_nan_medians():
    hist = pd.DataFrame({"Close": series(np.linspace(10, 20, 300) + np.sin(np.arange(300)))})
    fd = FundamentalData(
        ticker="LOSS",
        info={"trailingEps": -2.0, "forwardPE": -10.0},
        income_annual=annual_eps({"2019-12-31": -1.0, "2020-06-30": -2.0}),
    )
    m = op.compute_opportunity(fd, hist)
    assert np.isnan(m.pe_median_3y) and np.isnan(m.pe_median_5y)
    assert np.isnan(m.pe_forward)


def test_compute_opportunity_requires_history():
    with pytest.raises(ValueError):
        op.compute_opportunity(
            FundamentalData(ticker="NEW"), pd.DataFrame({"Close": series(range(10))})
        )

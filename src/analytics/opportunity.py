"""Opportunity Score (valuation & market timing) and linear regression channels.

Ported from ``scan_timing_final`` / ``plot_regression_canal_multi`` in ``finance.ipynb``.
Intentional fixes vs. the notebook (each covered by a unit test):

1. ``elif peg > 2: -30`` was a no-op in the notebook; the -30 PEG penalty is now applied.
2. The 5y P/E score divided by the *3y* median; it now uses the 5y median.
3. When EPS <= 0 the notebook reused ``pe_median_5y`` from the previous ticker of the loop;
   historical P/E medians are now ``NaN`` and the P/E scores take their minimum value
   (no earnings => cannot be "cheap vs. its own history").
4. ``pegRatio`` missing/``None``/<= 0/> 3 falls back to a neutral 1.5 (``None`` crashed the
   notebook and a negative PEG — shrinking earnings — earned the "cheap" bonus).
5. A non-positive forward P/E (expected losses) no longer earns the +20/+10 P/E bonus.
6. The bubble penalty covered ``[30, 50)`` and ``> 50``; exactly 50 is now penalised too.
7. YoY Net Income growth divides by ``abs(base)`` so a loss-to-profit swing is positive.
8. The final score is clipped to ``[0, 100]`` after the Sharpe malus (could go negative).
9. When a stock is quoted in a different currency than it reports in (SK Hynix on
   Frankfurt, TSMC ADR), historical EPS is rescaled to quote currency (see rule #11).

Rule changes requested by the user (not notebook bugs):

10. The 3y/5y historical P/E scores compare the *trailing* P/E (not the forward P/E) with
    the historical medians. Guard rail: a forward P/E strictly below 15 (and > 0) bypasses
    both comparisons and grants the full +20 / +10 points.
11. Historical P/E is a *true* trailing P/E history: each daily close divided by the TTM
    EPS known at that date (annual Diluted EPS at fiscal year-ends, refined with rolling
    4-quarter sums), instead of the notebook's ``close / current trailingEps`` — which,
    compared with the trailing P/E, would reduce to "price vs. median price". Days with
    non-positive TTM EPS are excluded. Yahoo exposes ~4 fiscal years, so the "5y" median
    covers the available history (see ``Hist. P/E Coverage (y)``). When quote and reporting
    currencies differ, EPS is scaled by a constant factor calibrated so that the latest TTM
    EPS equals price / trailing P/E (captures current FX and ADR ratio, not historical FX).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data import parsers
from src.data.yf_client import FundamentalData, fetch_fundamentals, fetch_price_history

TRADING_DAYS = 252
DEFAULT_RISK_FREE_RATE = 0.04
PEG_FALLBACK = 1.5
PEG_MAX_VALID = 3.0
FORWARD_PE_BYPASS = 15.0  # forward P/E below this grants full historical-P/E points
PE_3Y_MAX_POINTS = 20.0
PE_5Y_MAX_POINTS = 10.0
MIN_HISTORY_DAYS = 60
MIN_PE_HISTORY_DAYS = 126  # at least ~6 months of valid historical P/E for a median
EPS_KEYS = ("Diluted EPS", "Basic EPS")
SHARES_KEYS = ("Diluted Average Shares", "Basic Average Shares")
TTM_SPAN_DAYS = (250, 300)  # first-to-last quarter-end span of 4 consecutive quarters

COL_TICKER = "Ticker"
COL_NAME = "Name"
COL_TREND = "Trend (3y)"
COL_ZSCORE = "Z-Score (3y)"
COL_RSI = "RSI (14d)"
COL_SHARPE = "Sharpe (3y)"
COL_HIST_GROWTH = "3y Hist. Growth %"
COL_UPSIDE = "Upside Potential (%)"
COL_PEG = "PEG Ratio"
COL_PE_TRAILING = "Trailing P/E"
COL_PE_FORWARD = "Forward P/E"
COL_PE_MEDIAN_3Y = "3y Median Hist. P/E"
COL_PE_MEDIAN_5Y = "5y Median Hist. P/E"
COL_PE_COVERAGE = "Hist. P/E Coverage (y)"
COL_YOY_NI = "YoY Net Income Growth (%)"
COL_SCORE = "Opportunity Score"

TABLE_COLUMNS = [
    COL_TICKER,
    COL_NAME,
    COL_SCORE,
    COL_TREND,
    COL_ZSCORE,
    COL_RSI,
    COL_SHARPE,
    COL_HIST_GROWTH,
    COL_UPSIDE,
    COL_PEG,
    COL_PE_TRAILING,
    COL_PE_FORWARD,
    COL_PE_MEDIAN_3Y,
    COL_PE_MEDIAN_5Y,
    COL_PE_COVERAGE,
    COL_YOY_NI,
]

UPTREND_LABEL = "Uptrend 🟢"
DOWNTREND_LABEL = "Downtrend 🔴"


# ---------------------------------------------------------------------------
# Regression channel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionChannel:
    """Linear fit of price vs. trading-day ordinal, with residual standard deviation."""

    close: pd.Series
    fitted: pd.Series
    slope: float
    std_dev: float
    cagr_pct: float

    @property
    def z_score(self) -> float:
        """(last price - last fitted value) / residual std. ``NaN`` for a perfect fit."""
        if not np.isfinite(self.std_dev) or self.std_dev <= 1e-12:
            return np.nan
        return float((self.close.iloc[-1] - self.fitted.iloc[-1]) / self.std_dev)

    def bands(self) -> pd.DataFrame:
        """Trend line and +/-1, +/-2 standard-deviation bands."""
        s = self.std_dev
        return pd.DataFrame(
            {
                "Trend": self.fitted,
                "Upper 1 Std": self.fitted + s,
                "Lower 1 Std": self.fitted - s,
                "Upper 2 Std": self.fitted + 2 * s,
                "Lower 2 Std": self.fitted - 2 * s,
            }
        )


def fit_regression_channel(close: pd.Series) -> RegressionChannel:
    """Fit ``close ~ a * ordinal + b`` (scikit-learn) as in the notebook.

    CAGR is computed between the first and last fitted values over ``n / 252`` years;
    a non-positive first fitted value falls back to the first close (or 1.0).
    """
    y = close.dropna().astype(float)
    if len(y) < 2:
        raise ValueError("At least two prices are required for a regression channel")
    x = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(x, y.to_numpy())
    pred = model.predict(x)
    std_dev = float(np.std(y.to_numpy() - pred))

    start, end = float(pred[0]), float(pred[-1])
    if start <= 0:
        start = float(y.iloc[0]) if y.iloc[0] > 0 else 1.0
    years = len(y) / TRADING_DAYS
    cagr = ((end / start) ** (1 / years) - 1) * 100 if end > 0 else -100.0

    return RegressionChannel(
        close=y,
        fitted=pd.Series(pred, index=y.index),
        slope=float(model.coef_[0]),
        std_dev=std_dev,
        cagr_pct=float(cagr),
    )


PERIOD_OFFSETS: dict[str, pd.DateOffset] = {
    "10y": pd.DateOffset(years=10),
    "5y": pd.DateOffset(years=5),
    "3y": pd.DateOffset(years=3),
    "2y": pd.DateOffset(years=2),
    "1y": pd.DateOffset(years=1),
    "6mo": pd.DateOffset(months=6),
    "3mo": pd.DateOffset(months=3),
    "1mo": pd.DateOffset(months=1),
}


def slice_period(prices: pd.DataFrame | pd.Series, period: str) -> pd.DataFrame | pd.Series:
    """Keep the trailing ``period`` (e.g. ``"3y"``, ``"6mo"``) of a dated price series."""
    if period not in PERIOD_OFFSETS:
        raise ValueError(f"Unsupported period {period!r}; use one of {list(PERIOD_OFFSETS)}")
    if prices.empty:
        return prices
    start = prices.index[-1] - PERIOD_OFFSETS[period]
    return prices.loc[prices.index > start]


@dataclass(frozen=True)
class ChannelView:
    """Data for one panel of the multi-period regression channel grid."""

    period: str
    frame: pd.DataFrame  # Close, MA200, Trend, Upper/Lower 1 Std, Upper/Lower 2 Std
    cagr_pct: float
    z_score: float


def channel_view(history: pd.DataFrame, period: str) -> ChannelView:
    """Regression channel for one period. MA200 is computed on the *full* history first so it
    is visible on short windows (the notebook re-downloaded each period, leaving MA200 empty
    for 1y/6mo)."""
    close = history["Close"].astype(float)
    ma200 = close.rolling(window=200).mean()
    sliced = slice_period(close, period)
    channel = fit_regression_channel(sliced)
    frame = pd.concat(
        [sliced.rename("Close"), ma200.reindex(sliced.index).rename("MA200"), channel.bands()],
        axis=1,
    )
    return ChannelView(period, frame, channel.cagr_pct, channel.z_score)


# ---------------------------------------------------------------------------
# Technical & valuation indicators
# ---------------------------------------------------------------------------


def rsi(close: pd.Series, window: int = 14) -> float:
    """RSI with simple rolling means of gains/losses (as in the notebook, not Wilder's)."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=window).mean()
    g, lo = gain.iloc[-1], loss.iloc[-1]
    if not np.isfinite(g) or not np.isfinite(lo):
        return np.nan
    if lo == 0:
        return 100.0 if g > 0 else 50.0
    return float(100 - 100 / (1 + g / lo))


def sharpe_ratio(close: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE) -> float:
    """Annualised Sharpe ratio of daily returns in excess of a daily-compounded risk-free rate."""
    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = close.pct_change().dropna() - daily_rf
    std = excess.std()
    if not np.isfinite(std) or std <= 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS) * excess.mean() / std)


def clean_peg(raw: object) -> float:
    """Yahoo ``pegRatio`` with neutral fallback (1.5) when missing, <= 0 or > 3."""
    peg = parsers.safe_float(raw)
    if not np.isfinite(peg) or peg <= 0 or peg > PEG_MAX_VALID:
        return PEG_FALLBACK
    return peg


def positive_or_nan(value: float) -> float:
    return value if np.isfinite(value) and value > 0 else np.nan


def eps_in_quote_currency(info: dict) -> float:
    """Trailing EPS expressed in the currency the stock is quoted in (``NaN`` if <= 0)."""
    eps = parsers.info_float(info, "trailingEps")
    quote_ccy, report_ccy = info.get("currency"), info.get("financialCurrency")
    if quote_ccy and report_ccy and quote_ccy != report_ccy:
        price = parsers.info_float(info, "currentPrice")
        pe = parsers.info_float(info, "trailingPE")
        eps = price / pe if np.isfinite(price) and np.isfinite(pe) and pe > 0 else np.nan
    return positive_or_nan(eps)


def _eps_row(statement: pd.DataFrame | None) -> pd.Series | None:
    """Per-period EPS (Diluted, Basic, or Net Income / average shares), chronological."""
    eps = parsers.get_row(statement, EPS_KEYS)
    if eps is None:
        net_income = parsers.get_row(statement, parsers.NET_INCOME_KEYS)
        shares = parsers.get_row(statement, SHARES_KEYS)
        if net_income is None or shares is None:
            return None
        eps = (net_income / shares.where(shares > 0)).dropna()
        if eps.empty:
            return None
    return parsers.chronological(eps)


def ttm_eps_history(
    income_annual: pd.DataFrame | None, income_quarterly: pd.DataFrame | None
) -> pd.Series:
    """TTM EPS (reporting currency) at each period end, chronological.

    Fiscal-year EPS gives TTM at year-ends; sums of 4 consecutive quarters add TTM points
    at quarter-ends (and override the annual value on the same date).
    """
    points: dict[pd.Timestamp, float] = {}
    annual = _eps_row(income_annual)
    if annual is not None:
        points.update({pd.Timestamp(d): float(v) for d, v in annual.items()})
    quarterly = _eps_row(income_quarterly)
    if quarterly is not None and len(quarterly) >= 4:
        dates = pd.to_datetime(quarterly.index)
        lo, hi = TTM_SPAN_DAYS
        for i in range(3, len(quarterly)):
            if lo <= (dates[i] - dates[i - 3]).days <= hi:  # no missing quarter in the window
                points[pd.Timestamp(dates[i])] = float(quarterly.iloc[i - 3 : i + 1].sum())
    if not points:
        return pd.Series(dtype=float)
    return pd.Series(points, dtype=float).sort_index()


def eps_currency_factor(info: dict, ttm_eps: pd.Series) -> float:
    """Multiplier converting reporting-currency EPS into quote-currency EPS per quoted share.

    1.0 when currencies match; otherwise calibrated on today's price / trailing P/E.
    """
    quote_ccy, report_ccy = info.get("currency"), info.get("financialCurrency")
    if not quote_ccy or not report_ccy or quote_ccy == report_ccy:
        return 1.0
    eps_quote = eps_in_quote_currency(info)
    latest = float(ttm_eps.iloc[-1]) if not ttm_eps.empty else np.nan
    if np.isfinite(eps_quote) and np.isfinite(latest) and latest > 0:
        return eps_quote / latest
    return np.nan


def historical_pe_series(
    close: pd.Series,
    info: dict,
    income_annual: pd.DataFrame | None,
    income_quarterly: pd.DataFrame | None,
) -> pd.Series:
    """Daily trailing P/E: close / TTM EPS known at that date (rule #11).

    ``NaN`` before the first EPS point and while TTM EPS is non-positive.
    """
    ttm = ttm_eps_history(income_annual, income_quarterly)
    factor = eps_currency_factor(info, ttm)
    if ttm.empty or not np.isfinite(factor):
        return pd.Series(np.nan, index=close.index)
    eps = ttm * factor
    eps_daily = eps.reindex(close.index.union(eps.index)).ffill().reindex(close.index)
    return close / eps_daily.where(eps_daily > 0)


def _median_pe(pe: pd.Series) -> float:
    valid = pe.dropna()
    return float(valid.median()) if len(valid) >= MIN_PE_HISTORY_DAYS else np.nan


def yoy_net_income_growth_pct(
    income_quarterly: pd.DataFrame | None, income_annual: pd.DataFrame | None
) -> float:
    """Latest quarter vs. same quarter a year earlier; annual fallback. Base uses ``abs``."""

    def growth(latest: float, base: float) -> float:
        if not np.isfinite(latest) or not np.isfinite(base) or base == 0:
            return np.nan
        return (latest - base) / abs(base) * 100.0

    quarterly = parsers.get_row(income_quarterly, parsers.NET_INCOME_KEYS)
    if quarterly is not None and len(quarterly) >= 5:
        return growth(float(quarterly.iloc[0]), float(quarterly.iloc[4]))
    annual = parsers.get_row(income_annual, parsers.NET_INCOME_KEYS)
    if annual is not None and len(annual) >= 2:
        return growth(float(annual.iloc[0]), float(annual.iloc[1]))
    return np.nan


# ---------------------------------------------------------------------------
# Opportunity Score
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreInputs:
    peg: float
    z_score_3y: float
    pe_trailing: float
    pe_forward: float
    pe_median_3y: float
    pe_median_5y: float
    upside_pct: float
    hist_growth_3y_pct: float
    rsi_14: float
    sharpe_3y: float
    slope_3y: float


def _pe_distance_score(pe: float, median: float, max_points: float) -> float:
    """+max if P/E <= median + 1 point; linear malus down to -max otherwise.

    Missing/negative P/E or median => -max (cannot be cheap vs. history).
    """
    if not (np.isfinite(pe) and np.isfinite(median)) or pe <= 0 or median <= 0:
        return -max_points
    if pe - median <= 1:
        return max_points
    return float(np.clip((pe / median - 1) * -max_points, -max_points, 0))


def pe_history_scores(
    pe_trailing: float, pe_forward: float, median_3y: float, median_5y: float
) -> tuple[float, float]:
    """(3y score in [-20, 20], 5y score in [-10, 10]) — rule #10.

    Trailing P/E vs. 3y / 5y historical medians, unless 0 < forward P/E < 15, which grants
    the full points regardless of history.
    """
    if np.isfinite(pe_forward) and 0 < pe_forward < FORWARD_PE_BYPASS:
        return PE_3Y_MAX_POINTS, PE_5Y_MAX_POINTS
    return (
        _pe_distance_score(pe_trailing, median_3y, PE_3Y_MAX_POINTS),
        _pe_distance_score(pe_trailing, median_5y, PE_5Y_MAX_POINTS),  # fix #2: 5y median
    )


def peg_score(peg: float, z_score: float) -> float:
    if peg <= 1:
        if z_score < 0:
            return 30.0
        if z_score < 1:
            return 20.0
        if z_score < 2:
            return 10.0
        return 0.0
    if peg > 2:
        return -30.0  # fix #1: the notebook's bare `-30` expression was never assigned
    return 0.0


def bubble_multiplier(pe_trailing: float, pe_forward: float) -> float:
    valid = [pe for pe in (pe_trailing, pe_forward) if np.isfinite(pe) and pe > 0]
    if not valid:
        return 1.0
    lowest = min(valid)
    if lowest >= 50:  # fix #6: notebook used `> 50`, leaving exactly 50 unpenalised
        return 0.2
    if lowest >= 30:
        return 0.7
    return 1.0


def opportunity_score(s: ScoreInputs) -> float:
    pe_3y, pe_5y = pe_history_scores(s.pe_trailing, s.pe_forward, s.pe_median_3y, s.pe_median_5y)
    upside = s.upside_pct if np.isfinite(s.upside_pct) else 0.0
    growth = s.hist_growth_3y_pct if np.isfinite(s.hist_growth_3y_pct) else 0.0
    potential = (np.clip(upside * 1.4, -70, 70) + np.clip(growth * 6, -70, 70)) / 2

    valuation = max(peg_score(s.peg, s.z_score_3y), pe_3y + pe_5y)
    score = float(np.clip(valuation + potential, 0, 100))

    score *= bubble_multiplier(s.pe_trailing, s.pe_forward)
    if np.isfinite(s.rsi_14) and (s.rsi_14 >= 70 or s.rsi_14 < 30):
        score *= 0.8
    if np.isfinite(s.sharpe_3y) and s.sharpe_3y < 0.4:
        score -= 10
    if s.slope_3y < 0:
        score *= 0.2
    return float(np.clip(score, 0, 100))  # fix #8


@dataclass(frozen=True)
class OpportunityMetrics:
    ticker: str
    name: str
    trend: str
    z_score_3y: float
    rsi_14: float
    sharpe_3y: float
    hist_growth_3y_pct: float
    upside_pct: float
    peg: float
    pe_trailing: float
    pe_forward: float
    pe_median_3y: float
    pe_median_5y: float
    pe_history_years: float
    yoy_net_income_growth_pct: float
    opportunity_score: float

    def to_row(self) -> dict[str, object]:
        return {
            COL_TICKER: self.ticker,
            COL_NAME: self.name,
            COL_SCORE: self.opportunity_score,
            COL_TREND: self.trend,
            COL_ZSCORE: self.z_score_3y,
            COL_RSI: self.rsi_14,
            COL_SHARPE: self.sharpe_3y,
            COL_HIST_GROWTH: self.hist_growth_3y_pct,
            COL_UPSIDE: self.upside_pct,
            COL_PEG: self.peg,
            COL_PE_TRAILING: self.pe_trailing,
            COL_PE_FORWARD: self.pe_forward,
            COL_PE_MEDIAN_3Y: self.pe_median_3y,
            COL_PE_MEDIAN_5Y: self.pe_median_5y,
            COL_PE_COVERAGE: self.pe_history_years,
            COL_YOY_NI: self.yoy_net_income_growth_pct,
        }

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_opportunity(
    fd: FundamentalData,
    history_5y: pd.DataFrame,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> OpportunityMetrics:
    """Compute all Opportunity Score inputs from fundamentals + ~5y of daily closes."""
    close_5y = history_5y["Close"].dropna().astype(float)
    if len(close_5y) < MIN_HISTORY_DAYS:
        raise ValueError(f"{fd.ticker}: only {len(close_5y)} price points (< {MIN_HISTORY_DAYS})")
    close_3y = close_5y.tail(TRADING_DAYS * 3)
    info = fd.info

    channel_3y = fit_regression_channel(close_3y)
    channel_5y = fit_regression_channel(close_5y)

    price = parsers.info_float(info, "currentPrice")
    if not np.isfinite(price) or price <= 0:
        price = float(close_5y.iloc[-1])
    upper_2std = channel_5y.fitted.iloc[-1] + 2 * channel_5y.std_dev
    upside = (upper_2std - price) / price * 100

    pe_trailing = positive_or_nan(parsers.info_float(info, "trailingPE"))
    pe_forward = positive_or_nan(parsers.info_float(info, "forwardPE"))
    # Rule #11: true historical P/E; fix #3: NaN (never another ticker's) when unavailable.
    pe_history = historical_pe_series(close_5y, info, fd.income_annual, fd.income_quarterly)
    pe_median_3y = _median_pe(pe_history.loc[close_3y.index])
    pe_median_5y = _median_pe(pe_history)
    pe_coverage_years = float(pe_history.notna().sum() / TRADING_DAYS)

    inputs = ScoreInputs(
        peg=clean_peg(info.get("pegRatio")),
        z_score_3y=channel_3y.z_score,
        pe_trailing=pe_trailing,
        pe_forward=pe_forward,
        pe_median_3y=pe_median_3y,
        pe_median_5y=pe_median_5y,
        upside_pct=float(upside),
        hist_growth_3y_pct=channel_3y.cagr_pct,
        rsi_14=rsi(close_3y),
        sharpe_3y=sharpe_ratio(close_3y, risk_free_rate),
        slope_3y=channel_3y.slope,
    )
    return OpportunityMetrics(
        ticker=fd.ticker,
        name=fd.name,
        trend=UPTREND_LABEL if channel_3y.slope >= 0 else DOWNTREND_LABEL,
        z_score_3y=inputs.z_score_3y,
        rsi_14=inputs.rsi_14,
        sharpe_3y=inputs.sharpe_3y,
        hist_growth_3y_pct=inputs.hist_growth_3y_pct,
        upside_pct=inputs.upside_pct,
        peg=inputs.peg,
        pe_trailing=pe_trailing,
        pe_forward=pe_forward,
        pe_median_3y=pe_median_3y,
        pe_median_5y=pe_median_5y,
        pe_history_years=pe_coverage_years,
        yoy_net_income_growth_pct=yoy_net_income_growth_pct(fd.income_quarterly, fd.income_annual),
        opportunity_score=opportunity_score(inputs),
    )


def analyze_opportunity(
    ticker: str, risk_free_rate: float = DEFAULT_RISK_FREE_RATE
) -> OpportunityMetrics:
    """Fetch (cached) fundamentals + 5y prices and compute Opportunity metrics for one ticker."""
    return compute_opportunity(
        fetch_fundamentals(ticker), fetch_price_history(ticker, "5y"), risk_free_rate
    )


def build_opportunity_table(
    metrics: list[OpportunityMetrics], names: dict[str, str] | None = None
) -> pd.DataFrame:
    if not metrics:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    df = pd.DataFrame([m.to_row() for m in metrics], columns=TABLE_COLUMNS)
    if names:
        df[COL_NAME] = df[COL_TICKER].map(names).fillna(df[COL_NAME])
    return df.sort_values(COL_SCORE, ascending=False, kind="stable").reset_index(drop=True)

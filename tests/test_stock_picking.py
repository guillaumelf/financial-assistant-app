"""Stock Picking Quality/Value engine: signals, IBKR fees, allocation, DCA simulation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.analytics import opportunity
from src.analytics import stock_picking as sp

CFG = sp.load_config()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_shipped_config():
    assert list(CFG.default_pool) == [
        "AAPL",
        "GOOGL",
        "NVDA",
        "AMZN",
        "META",
        "MSFT",
        "AVGO",
        "V",
        "MA",
        "BKNG",
    ]
    assert CFG.benchmark == "SPY" and CFG.monthly_contribution == 1000
    assert CFG.channel_days == 756 and CFG.rsi_threshold == 30
    assert [s.std for s in CFG.strategies] == [1.0, 2.0]


def test_invalid_config_is_rejected():
    with pytest.raises(sp.StockPickingConfigError):
        sp.validate_config(dataclasses.replace(CFG, tax_rate=1.2))
    with pytest.raises(sp.StockPickingConfigError):
        sp.validate_config(dataclasses.replace(CFG, strategies=()))


# ---------------------------------------------------------------------------
# Point-in-time signals: same maths as the Opportunity tab
# ---------------------------------------------------------------------------


def noisy_prices(n: int, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(100 + 0.05 * np.arange(n) + rng.normal(0, 2, n).cumsum() * 0.3, days)


def test_rolling_channel_matches_the_opportunity_fit():
    close = noisy_prices(400)
    roll = sp.rolling_channel(close, 120)
    assert roll.iloc[:119].isna().all().all()
    for end in (119, 250, 399):
        fit = opportunity.fit_regression_channel(close.iloc[end - 119 : end + 1])
        assert roll["Trend"].iloc[end] == pytest.approx(fit.fitted.iloc[-1], rel=1e-9)
        assert roll["Std"].iloc[end] == pytest.approx(fit.std_dev, rel=1e-6)


def test_rsi_series_matches_the_opportunity_rsi():
    close = noisy_prices(200, seed=3)
    series = sp.rsi_series(close, 14)
    for end in (30, 120, 199):
        assert series.iloc[end] == pytest.approx(opportunity.rsi(close.iloc[: end + 1], 14))


def dip_then_rebound() -> pd.Series:
    """Steady uptrend, a sharp drop well below the channel, then a rebound."""
    days = pd.bdate_range("2018-01-01", periods=300)
    up = 100 + 0.2 * np.arange(250) + np.tile([0.0, 0.6, -0.4, 0.3], 63)[:250]
    drop = up[-1] - 3.0 * np.arange(1, 31)
    rebound = drop[-1] + 2.0 * np.arange(1, 21)
    return pd.Series(np.r_[up, drop, rebound], index=days)


def test_buy_signal_waits_for_the_rsi_to_turn_up_inside_the_zone():
    cfg = dataclasses.replace(CFG, channel_days=200)
    close = dip_then_rebound()
    sig = sp.buy_signals(close, 1.0, cfg)
    rsi = sp.rsi_series(close, cfg.rsi_window)
    fired = sig.index[sig.to_numpy()]
    assert len(fired) == 1  # no buy while it falls, one buy when the RSI turns up
    day = fired[0]
    pos = close.index.get_loc(day)
    assert pos > 280  # during the rebound, not during the drop
    assert rsi.iloc[pos - 1] <= 30 < rsi.iloc[pos]
    channel = sp.rolling_channel(close, 200)
    assert close.iloc[pos] <= channel["Trend"].iloc[pos] - channel["Std"].iloc[pos]


def test_no_signal_without_a_full_channel_window():
    cfg = dataclasses.replace(CFG, channel_days=500)
    assert not sp.buy_signals(dip_then_rebound(), 1.0, cfg).any()


# ---------------------------------------------------------------------------
# IBKR Pro Tiered fees
# ---------------------------------------------------------------------------


def test_us_tiered_fees():
    usd = CFG.fees["USD"]
    third = usd.third_party_per_share
    passthrough = 1 + usd.pass_through_pct_of_commission
    # 10 shares at $100: 0.035 commission -> USD 0.35 minimum.
    assert usd.commission(10, 1000, 0) == pytest.approx(0.35 * passthrough + 10 * third)
    # Tiny order: the 1% cap wins over the minimum.
    assert usd.commission(0.1, 10, 0) == pytest.approx(0.10 * passthrough + 0.1 * third)
    # 2,000 shares straddling the 300,000-share tier: marginal rates.
    raw = 1000 * 0.0035 + 1000 * 0.002
    assert usd.commission(2000, 200_000, 299_000) == pytest.approx(raw * passthrough + 2000 * third)


def test_eur_tiered_fees_and_fx():
    eur = CFG.fees["EUR"]
    assert eur.commission(5, 1000, 0) == pytest.approx(1.25)  # 0.05% = 0.50 -> EUR 1.25 min
    assert eur.commission(50, 10_000, 0) == pytest.approx(5.0)  # 0.05%
    assert CFG.schedule("CHF") is eur  # other currencies use the EUR schedule
    assert CFG.fx_fee.fee(1000) == 2.0  # USD 2 minimum


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "cash", "expected"),
    [
        ([0, 0], 100, [50, 50]),
        ([100, 0], 50, [0, 50]),  # the underweight one first
        ([100, 0], 300, [100, 200]),  # then equal weights
        ([500], 80, [80]),  # a single eligible stock takes everything, no cap
        ([10, 30, 70], 40, [30, 10, 0]),
    ],
)
def test_water_fill(values, cash, expected):
    out = sp.water_fill(np.array(values, float), cash)
    assert out == pytest.approx(expected)
    assert out.sum() == pytest.approx(cash)


@pytest.mark.parametrize(
    ("values", "cash", "caps", "expected"),
    [
        ([500], 80, [30], [30]),  # capped: the rest of the cash waits
        ([0, 0], 100, [20, 100], [20, 80]),  # the capped line stops, the other one fills
        ([0, 0, 0], 90, [10, 10, 100], [10, 10, 70]),
        ([0, 0], 100, [0, 0], [0, 0]),  # nobody can take anything
        ([0, 0], 60, [100, 100], [30, 30]),  # caps not reached: plain equal weights
    ],
)
def test_water_fill_with_caps(values, cash, caps, expected):
    out = sp.water_fill(np.array(values, float), cash, np.array(caps, float))
    assert out == pytest.approx(expected)
    assert (out <= np.array(caps) + 1e-9).all() and out.sum() <= cash + 1e-9


def test_to_calendar_moves_foreign_dates_to_the_next_trading_day():
    cal = pd.DatetimeIndex(["2024-01-02", "2024-01-04", "2024-01-05"])
    events = pd.Series(
        [1.0, 2.0, 5.0], index=pd.to_datetime(["2024-01-03", "2024-01-04", "2024-02-01"])
    )
    out = sp.to_calendar(events, cal)
    assert out.tolist() == [0.0, 3.0, 0.0]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def synthetic_market(close: pd.Series, dividend_day: int | None = None) -> sp.PickingMarket:
    cal = close.index
    bench = pd.Series(100 * 1.0003 ** np.arange(len(cal)), cal)
    divs = pd.DataFrame({"AAA": 0.0, "BBB": 0.0}, index=cal)
    if dividend_day is not None:
        divs.iloc[dividend_day, 0] = 1.0
    flat = pd.Series(50.0, cal)
    return sp.PickingMarket(
        signal_close={"AAA": close, "BBB": flat},
        price_usd=pd.DataFrame({"AAA": close, "BBB": flat}),
        dividend_usd=divs,
        fx_usd=pd.DataFrame({"AAA": 1.0, "BBB": 1.0}, index=cal),
        currency={"AAA": "USD", "BBB": "USD"},
        benchmark=bench,
        cash_return=pd.Series(0.0001, cal),
        names={"AAA": "Alpha", "BBB": "Beta"},
    )


@pytest.fixture
def result():
    cfg = dataclasses.replace(CFG, channel_days=200, max_position_weight=1.0)
    close = dip_then_rebound()
    market = synthetic_market(close, dividend_day=295)
    return sp.simulate(market, cfg, close.index[0], close.index[-1])


def test_deposits_and_passive_dca(result):
    months = result.contribution_dates
    assert len(months) == len(pd.period_range("2018-01", result.end, freq="M"))
    passive = result.strategies[sp.PASSIVE_KEY]
    assert passive.invested.iloc[-1] == 1000 * len(months)
    assert len(passive.trades) == len(months)  # every month, the whole contribution
    assert passive.fees == pytest.approx(passive.trades["fee_usd"].sum())
    assert (passive.trades["fee_usd"] >= 0.35).all()  # IBKR minimum per order
    assert passive.taxes == 0.0  # accumulating ETF: no tax before a sale
    assert passive.cash.iloc[-1] == pytest.approx(0.0)


def test_active_waits_in_cash_then_spends_everything_on_the_signal(result):
    lower1 = result.strategies["lower_1std"]
    trades = lower1.trades
    assert len(trades) == 1 and trades["ticker"].iloc[0] == "AAA"  # BBB is flat: no signal
    day = trades["date"].iloc[0]
    before = lower1.cash.loc[:day].iloc[-2]
    assert trades["amount_usd"].iloc[0] == pytest.approx(
        before * (1 + 0.0001 * (1 - CFG.tax_rate))
        + (1000 if day in result.contribution_dates else 0),
        rel=1e-6,
    )
    assert lower1.cash.loc[day] == pytest.approx(0.0, abs=1e-9)
    # Cash interest and the dividend are taxed at the flat tax as they are paid.
    assert lower1.taxes > 0
    assert (lower1.holdings >= 0).all()  # never sells


def test_a_buy_never_takes_a_line_above_the_max_weight():
    cfg = dataclasses.replace(CFG, channel_days=200, max_position_weight=0.3, cap_from_lines=0)
    close = dip_then_rebound()
    res = sp.simulate(synthetic_market(close), cfg, close.index[0], close.index[-1])
    lower1 = res.strategies["lower_1std"]
    first = lower1.trades.iloc[0]
    bought, cash_after = first["amount_usd"], lower1.cash.loc[first["date"]]
    assert bought / (bought + cash_after) == pytest.approx(0.3, rel=0.01)  # capped at 30%
    assert cash_after > 0  # the rest waits for the next signal


def test_no_cap_while_the_portfolio_has_few_lines():
    cfg = dataclasses.replace(CFG, channel_days=200, max_position_weight=0.3, cap_from_lines=5)
    close = dip_then_rebound()
    res = sp.simulate(synthetic_market(close), cfg, close.index[0], close.index[-1])
    first = res.strategies["lower_1std"].trades.iloc[0]
    assert res.strategies["lower_1std"].cash.loc[first["date"]] == pytest.approx(0, abs=1e-9)


def test_minus_2_std_is_pickier(result):
    assert len(result.strategies["lower_2std"].trades) <= len(
        result.strategies["lower_1std"].trades
    )


def test_metrics_and_composition(result):
    m = result.metrics()
    assert list(m.index) == [sp.PASSIVE_LABEL, "Quality below -1 std", "Quality below -2 std"]
    assert (m["invested_usd"] == m["invested_usd"].iloc[0]).all()
    assert np.isfinite(m["xirr_pct"]).all()
    assert (m["max_drawdown_pct"] <= 0).all()
    # Tax only on the gain: gain before tax - tax if sold = gain after tax.
    assert (m["gain_before_tax_usd"] - m["tax_if_sold_usd"]).to_numpy() == pytest.approx(
        m["gain_usd"].to_numpy()
    )
    comp = result.composition("lower_1std")
    assert comp.sum() == pytest.approx(
        result.strategies["lower_1std"].holdings.sum()
        + result.strategies["lower_1std"].cash.iloc[-1]
    )


def test_xirr_and_time_weighted_index():
    dates = pd.date_range("2020-01-01", periods=12, freq="MS")
    assert sp.xirr(dates, 100, dates[-1], 1200) == pytest.approx(0.0, abs=1e-9)
    assert sp.xirr(dates, 100, dates[-1], 1300) > 0
    days = pd.date_range("2020-01-01", periods=3)
    invested = pd.Series([100.0, 200.0, 200.0], days)
    value = pd.Series([100.0, 210.0, 189.0], days)  # +10% on the first 100, then -10%
    twr = sp.time_weighted_index(value, invested)
    assert twr.tolist() == pytest.approx([1.0, 1.1, 0.99])
    assert sp.drawdown(twr).min() == pytest.approx(-0.1)

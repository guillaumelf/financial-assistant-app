"""Composite price series: blend, splice, currency conversion and hedging, bad ticks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics import macro_quadrants as mq
from src.data import composite as c

DAYS = pd.bdate_range("2024-01-01", periods=5)


def frame(**columns: list[float]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=DAYS[: len(next(iter(columns.values())))])


def returns(series: pd.Series) -> list[float]:
    return (series / series.shift(1) - 1).dropna().tolist()


def test_plain_ticker_is_its_closes_with_short_gaps_filled():
    raw = frame(A=[10.0, np.nan, 12.0, 13.0, np.nan])
    assert c.build_series("A", raw).tolist() == [10.0, 10.0, 12.0, 13.0, 13.0]
    assert c.build_series("MISSING", raw).isna().all()


def test_blend_weights_daily_returns():
    raw = frame(A=[100.0, 110.0, 110.0], B=[50.0, 50.0, 45.0])
    level = c.build_series({"blend": {"A": 0.6, "B": 0.4}}, raw)
    assert level.iloc[0] == 100.0
    assert returns(level) == pytest.approx([0.06, -0.04])


def test_blend_starts_when_every_leg_trades():
    raw = frame(A=[100.0, 101.0, 102.0], B=[np.nan, 50.0, 51.0])
    level = c.build_series({"blend": {"A": 0.5, "B": 0.5}}, raw)
    assert np.isnan(level.iloc[0]) and level.iloc[1] == 100.0


def test_splice_hands_over_to_the_newer_series_once_it_trades():
    raw = frame(OLD=[100.0, 110.0, 121.0, 121.0, 121.0], NEW=[np.nan, np.nan, 50.0, 53.0, 50.35])
    level = c.build_series({"splice": ["OLD", "NEW"]}, raw)
    # Old returns until the new fund has a return of its own (+6% then -5%; old is flat).
    assert returns(level) == pytest.approx([0.10, 0.10, 0.06, -0.05])
    assert level.iloc[0] == 100.0


def test_convert_divides_by_the_fx_quote():
    raw = frame(USD_ASSET=[100.0, 100.0, 110.0], EURUSD=[1.0, 1.25, 1.1])
    level = c.build_series({"convert": "USD_ASSET", "fx": "EURUSD"}, raw)
    assert level.tolist() == pytest.approx([100.0, 80.0, 100.0])  # dollar fall = euro loss


def test_hedge_adds_the_short_rate_gap():
    raw = frame(
        HEDGED_USD=[100.0, 101.0, 102.01],
        EUR_CASH=[100.0, 100.1, 100.2001],
        USD_CASH=[100.0, 100.4, 100.8016],
    )
    spec = {"hedge": "HEDGED_USD", "receive": "EUR_CASH", "pay": "USD_CASH"}
    level = c.build_series(spec, raw)
    assert returns(level) == pytest.approx([0.01 + 0.001 - 0.004] * 2)


def test_one_day_bad_ticks_are_dropped_but_real_moves_kept():
    fx = pd.Series([1.27, 1.27, 1.49, 1.29, 1.30], index=DAYS)
    assert c.drop_spikes(fx).isna().tolist() == [False, False, True, False, False]
    crash = pd.Series([100.0, 100.0, 85.0, 86.0, 84.0], index=DAYS)  # not undone: kept
    assert c.drop_spikes(crash).notna().all()
    raw = pd.DataFrame({"FX": fx})
    assert c.build_series("FX", raw).iloc[2] == 1.27  # filled with the previous close


def test_spec_helpers():
    spec = {
        "splice": [
            {"convert": {"blend": {"SPY": 0.5, "VGTSX": 0.5}}, "fx": "EURUSD=X"},
            {"convert": "ACWI", "fx": "EURUSD=X"},
            "IUSQ.DE",
        ]
    }
    c.validate_spec(spec)
    assert c.spec_tickers(spec) == ["SPY", "VGTSX", "EURUSD=X", "ACWI", "IUSQ.DE"]
    assert c.priced_tickers(spec) == []  # converts currencies
    assert c.priced_tickers({"splice": [{"blend": {"A": 0.5, "B": 0.5}}, "C"]}) == ["A", "B", "C"]
    assert c.describe({"splice": [{"blend": {"A": 0.5, "B": 0.5}}, "C"]}) == "50% A + 50% B → C"
    hedge = {"hedge": "PFORX", "receive": "XEON.DE", "pay": "BIL"}
    assert c.spec_tickers(hedge) == ["PFORX", "XEON.DE", "BIL"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"blend": {"A": 0.5, "B": 0.4}}, "sum to 1"),
        ({"splice": []}, "oldest to newest"),
        ({"convert": "A"}, "fx"),
        ({"hedge": "A", "receive": "X"}, "receive"),
        ({"blend": {"A": 1.0}, "splice": ["A"]}, "exactly one"),
        ({"mystery": "A"}, "exactly one"),
    ],
)
def test_malformed_specs_are_rejected(spec, message):
    with pytest.raises(c.SeriesSpecError, match=message):
        c.validate_spec(spec)


def test_macro_resolver_accepts_composite_proxies_in_the_region_currency():
    n = 40
    idx = pd.bdate_range("2020-01-01", periods=n)
    data = {t: np.linspace(10, 20, n) for t in ("OLD", "NEW", "OIL", "GOLD", "B1", "B2", "FX")}
    data["NEW"] = np.where(np.arange(n) < 20, np.nan, data["NEW"])
    currencies = dict.fromkeys(data, "USD")
    config = {
        "moving_average_years": 1,
        "trading_days_per_year": 10,
        "regions": {
            "Testland": {
                "currency": "USD",
                "proxies": {
                    "Equities": [{"convert": "OLD", "fx": "FX"}, {"splice": ["OLD", "NEW"]}],
                    "Oil": ["OIL"],
                    "Gold": ["GOLD"],
                    "Bonds": [{"blend": {"B1": 0.4, "B2": 0.6}}],
                },
            }
        },
    }

    def loader(tickers, _period):
        return pd.DataFrame({t: data[t] for t in tickers}, index=idx)

    resolved = mq.resolve_region_proxies(
        "Testland", config, currency_lookup=currencies.get, closes_loader=loader
    )
    assert resolved.tickers["Equities"] == "OLD → NEW"
    assert resolved.tickers["Bonds"] == "40% B1 + 60% B2"
    assert "not allowed" in resolved.rejected["OLD in FX"]
    assert len(resolved.closes) == n

    currencies["B2"] = "EUR"  # one leg in another currency: the composite is rejected
    with pytest.raises(mq.MacroDataError, match="B2 quoted in EUR"):
        mq.resolve_region_proxies(
            "Testland", config, currency_lookup=currencies.get, closes_loader=loader
        )

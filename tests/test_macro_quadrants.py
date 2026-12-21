import numpy as np
import pandas as pd
import pytest

from src.analytics import macro_quadrants as mq
from src.analytics.macro_quadrants import MacroDataError, Quadrant


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (5.0, -3.0, Quadrant.DISINFLATIONARY_BOOM),
        (5.0, 3.0, Quadrant.INFLATIONARY_BOOM),
        (-5.0, 3.0, Quadrant.INFLATIONARY_BUST),
        (-5.0, -3.0, Quadrant.DEFLATIONARY_BUST),
        (0.0, 0.0, Quadrant.INFLATIONARY_BOOM),  # zero counts as positive (notebook)
        (0.0, -0.1, Quadrant.DISINFLATIONARY_BOOM),
        (-0.1, 0.0, Quadrant.INFLATIONARY_BUST),
    ],
)
def test_classify_quadrant(x, y, expected):
    assert mq.classify_quadrant(x, y) is expected


def test_classify_quadrant_rejects_nan():
    with pytest.raises(ValueError):
        mq.classify_quadrant(np.nan, 1.0)


def test_shipped_config_quadrants_match_enum():
    cfg = mq.load_macro_config()
    assert set(cfg["quadrants"]) == {q.value for q in Quadrant}
    for region in cfg["regions"].values():
        assert set(region["proxies"]) == set(mq.ROLES)
        assert region["currency"] in {"USD", "EUR"}


# --- Ratios ------------------------------------------------------------------


def make_closes(n: int, equities=None, oil=None, gold=None, bonds=None) -> pd.DataFrame:
    idx = pd.bdate_range("2010-01-01", periods=n)
    ones = np.ones(n)
    return pd.DataFrame(
        {
            "Equities": equities if equities is not None else ones * 100,
            "Oil": oil if oil is not None else ones * 50,
            "Gold": gold if gold is not None else ones * 20,
            "Bonds": bonds if bonds is not None else ones * 10,
        },
        index=idx,
    )


def test_compute_ratios_deviation_from_ma():
    n = 20
    equities = np.full(n, 100.0)
    equities[-1] = 120.0  # last ratio 2.4 vs MA (4 * 2 + 2.4) / 5 = 2.08
    ratios = mq.compute_ratios(make_closes(n, equities=equities), window=5)
    assert ratios[mq.GROWTH_RATIO].iloc[-1] == pytest.approx(2.4)
    assert ratios[mq.X_COL].iloc[-1] == pytest.approx((2.4 / 2.08 - 1) * 100)
    assert ratios[mq.Y_COL].iloc[-1] == pytest.approx(0.0)
    assert ratios[mq.X_COL].iloc[:4].isna().all()  # before the first full window


def test_monthly_trail_and_regime_duration():
    idx = pd.bdate_range("2024-01-01", "2024-06-28")
    x = np.where(idx.month <= 3, -2.0, 3.0)
    y = np.full(len(idx), -1.0)
    ratios = pd.DataFrame({mq.X_COL: x, mq.Y_COL: y}, index=idx)
    trail = mq.monthly_trail(ratios, months=12)
    assert len(trail) == 6
    assert trail["Quadrant"].iloc[0] == Quadrant.DEFLATIONARY_BUST.value
    assert trail["Quadrant"].iloc[-1] == Quadrant.DISINFLATIONARY_BOOM.value
    assert mq.months_in_current_regime(trail) == 3
    assert len(mq.monthly_trail(ratios, months=2)) == 2


# --- Proxy resolution: single-currency rule ------------------------------------

CONFIG = {
    "moving_average_years": 1,
    "trading_days_per_year": 10,
    "regions": {
        "Testland": {
            "currency": "EUR",
            "proxies": {
                "Equities": ["EQ_USD", "EQ_EUR"],
                "Oil": ["OIL_SHORT", "OIL_EUR"],
                "Gold": ["GOLD_EUR"],
                "Bonds": ["BOND_EUR"],
            },
        }
    },
    "quadrants": {"Disinflationary Boom": {"favored_assets": ["Growth Equities"]}},
}
CURRENCIES = {
    "EQ_USD": "USD",
    "EQ_EUR": "EUR",
    "OIL_SHORT": "EUR",
    "OIL_EUR": "EUR",
    "GOLD_EUR": "EUR",
    "BOND_EUR": "EUR",
}


def fake_closes(n: int = 40):
    idx = pd.bdate_range("2020-01-01", periods=n)
    data = {t: np.linspace(10, 20, n) for t in CURRENCIES}
    data["OIL_SHORT"] = np.where(np.arange(n) < n - 5, np.nan, 5.0)  # too little history

    def loader(tickers, _period):
        return pd.DataFrame({t: data[t] for t in tickers}, index=idx)

    return loader


def test_resolver_rejects_foreign_currency_and_short_history():
    resolved = mq.resolve_region_proxies(
        "Testland",
        CONFIG,
        currency_lookup=CURRENCIES.get,
        closes_loader=fake_closes(),
    )
    assert resolved.tickers == {
        "Equities": "EQ_EUR",
        "Oil": "OIL_EUR",
        "Gold": "GOLD_EUR",
        "Bonds": "BOND_EUR",
    }
    assert "USD" in resolved.rejected["EQ_USD"]
    assert "daily closes" in resolved.rejected["OIL_SHORT"]
    assert list(resolved.closes.columns) == list(mq.ROLES)


def test_resolver_fails_when_no_candidate_in_region_currency():
    currencies = {**CURRENCIES, "GOLD_EUR": "USD"}
    with pytest.raises(MacroDataError, match="Gold"):
        mq.resolve_region_proxies(
            "Testland", CONFIG, currency_lookup=currencies.get, closes_loader=fake_closes()
        )


def test_resolver_unknown_currency_is_rejected():
    currencies = {**CURRENCIES, "BOND_EUR": None}
    with pytest.raises(MacroDataError, match="Bonds"):
        mq.resolve_region_proxies(
            "Testland", CONFIG, currency_lookup=currencies.get, closes_loader=fake_closes()
        )


def test_resolver_unknown_region():
    with pytest.raises(MacroDataError):
        mq.resolve_region_proxies("Atlantis", CONFIG)


def test_compute_regime_end_to_end():
    n = 400
    idx = pd.bdate_range("2020-01-01", periods=n)
    equities = np.linspace(100, 300, n)  # equities outpace oil -> growth up
    closes = make_closes(n, equities=equities)
    closes.index = idx
    resolved = mq.ResolvedProxies("Testland", "EUR", {r: r for r in mq.ROLES}, closes)
    regime = mq.compute_regime(resolved, CONFIG, trail_months=12)
    assert regime.x_growth > 0 and regime.y_inflation == pytest.approx(0.0)
    assert regime.quadrant is Quadrant.INFLATIONARY_BOOM  # y == 0 counts as inflationary
    summary = regime.summary()
    assert summary["current_regime"] == "Inflationary Boom"
    assert summary["months_in_current_regime"] >= 1

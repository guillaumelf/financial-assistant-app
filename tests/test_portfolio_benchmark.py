"""Stock picking vs index funds bought with the same money; euro conversion of Yahoo closes."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.portfolio import benchmark as bm
from src.portfolio import prices

DAYS = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])


def _tx(rows: list[tuple]) -> pd.DataFrame:
    cols = ["date", "sleeve_id", "instrument_id", "kind", "amount", "quantity"]
    df = pd.DataFrame(rows, columns=cols)
    df["account_id"] = 1
    return df


def test_daily_flows_net_and_sign():
    tx = _tx(
        [
            (date(2026, 1, 5), 7, None, "Buy", 1000.0, None),
            (date(2026, 1, 6), 7, None, "Sell", 300.0, None),
            (date(2026, 1, 6), 7, None, "Buy", 100.0, None),  # same-day arbitrage nets
            (date(2026, 1, 7), 7, None, "Dividend", 10.0, None),
            (date(2026, 1, 7), 7, 1, "Opening", 999.0, 1.0),  # not money moved
            (date(2026, 1, 7), 8, None, "Buy", 50.0, None),  # another sleeve
        ]
    )
    flows = bm.daily_flows(tx, 7)
    assert list(flows) == [1000.0, -200.0, -10.0]


def test_shadow_path_buys_and_sells_same_money():
    closes = pd.Series([100.0, 110.0, 121.0, 110.0], index=DAYS)
    flows = pd.Series(
        [1000.0, -220.0, 500.0],
        index=pd.to_datetime(["2026-01-04", "2026-01-07", "2026-01-10"]),  # Sunday / after end
    )
    path = bm.shadow_path(flows, closes)
    # 1000 € on 4/01 executes at the 5/01 close: 10 units; 220 € sold on 7/01 at 121: -1.818.
    assert path["value"].iloc[0] == pytest.approx(1000.0)
    assert path.loc["2026-01-07", "value"] == pytest.approx((10 - 220 / 121) * 121)
    # A flow after the last close executes at the last close.
    assert path["value"].iloc[-1] == pytest.approx((10 - 220 / 121 + 500 / 110) * 110)
    assert path["invested"].iloc[-1] == pytest.approx(1280.0)
    assert bm.shadow_path(pd.Series(dtype=float), closes).empty


def test_sleeve_path_follows_units_from_first_holding():
    closes = pd.DataFrame(
        {"AAA": [10.0, 11.0, None, 12.0], "BBB": [20.0, 20.0, 21.0, 22.0]}, index=DAYS
    )
    tx = _tx(
        [
            (date(2026, 1, 6), 7, 1, "Opening", 100.0, 10.0),
            (date(2026, 1, 7), 7, 2, "Buy", 42.0, 2.0),
            (date(2026, 1, 8), 7, 1, "Sell", 60.0, 5.0),
            (date(2026, 1, 5), 7, None, "Buy", 1.0, None),  # sleeve-level: ignored here
        ]
    )
    path = bm.sleeve_path(tx, 7, closes, {1: "AAA", 2: "BBB"})
    assert list(path.index) == list(DAYS[1:])  # starts at the first instrument-level trade
    assert path.iloc[0] == pytest.approx(10 * 11.0)
    assert path.iloc[1] == pytest.approx(10 * 11.0 + 2 * 21.0)  # missing close forward-filled
    assert path.iloc[2] == pytest.approx(5 * 12.0 + 2 * 22.0)
    assert bm.sleeve_path(tx.iloc[3:], 7, closes, {1: "AAA"}).empty


def test_summary_gain_and_rate():
    flows = pd.Series([1000.0, -100.0], index=pd.to_datetime(["2025-01-01", "2025-07-01"]))
    s = bm.summary(flows, 1000.0, pd.Timestamp("2026-01-01"))
    assert s["gain"] == pytest.approx(100.0) and s["gain_pct"] == pytest.approx(0.1)
    assert s["annual_return"] > 0.09


def test_eur_closes_converts_with_fx(monkeypatch):
    idx = pd.to_datetime(["2026-01-05", "2026-01-06"])
    data = {
        "US1": [100.0, 110.0],
        "EU1": [50.0, 51.0],
        "UK1": [1000.0, 1000.0],
        "EURUSD=X": [1.25, 1.10],
        "EURGBP=X": [0.8, 0.8],
    }
    currencies = {"US1": "USD", "EU1": "EUR", "UK1": "GBp"}

    def closes(tickers, period):
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=idx)

    monkeypatch.setattr(prices, "download_closes", closes)
    monkeypatch.setattr(
        prices, "fetch_quote_currency", lambda t: currencies[t].upper() if t in currencies else None
    )
    monkeypatch.setattr(prices, "fetch_info", lambda t: {"currency": currencies.get(t)})
    out = prices.eur_closes(("US1", "EU1", "UK1", "XX"))
    assert list(out.columns) == ["US1", "EU1", "UK1"]
    assert list(out["US1"]) == pytest.approx([80.0, 100.0])
    assert list(out["EU1"]) == [50.0, 51.0]
    assert list(out["UK1"]) == pytest.approx([12.5, 12.5])  # pence / 100 / EURGBP
    assert prices.eur_closes(()).empty


def test_donut_slices_all_stocks_and_stable_colors():
    from src.ui.portfolio import common
    from src.ui.portfolio import page_stocks as ps

    df = pd.DataFrame(
        {"iid": range(1, 13), "ticker": [f"T{i}" for i in range(1, 13)],
         "company": "x", "value": [float(v) for v in range(12, 0, -1)]}
    )  # fmt: skip
    slices = ps.donut_slices(df)
    assert list(slices["label"]) == [f"T{i}" for i in range(1, 13)]  # every stock shown
    assert len(set(slices["color"])) == 12
    # Colour follows the stock, not its rank: T1 keeps slot 1 when T2 grows past it.
    df.loc[df["ticker"] == "T2", "value"] = 50.0
    again = ps.donut_slices(df).set_index("label")["color"]
    assert again["T1"] == common.SERIES_COLORS[0] and again["T2"] == common.SERIES_COLORS[1]
    assert ps.donut_slices(df.assign(value=0.0)).empty


def test_performance_tint():
    from src.ui.portfolio import page_stocks as ps

    assert "rgba(0, 138, 23, 0.55)" in ps._perf_style(0.8)  # capped
    assert "rgba(236, 70, 71, 0.28)" in ps._perf_style(-0.25)
    assert ps._perf_style(float("nan")) == ""


def test_twr_ignores_deposits_and_matches_the_price_move():
    closes = pd.Series([10.0, 11.0, 12.1, 11.0], index=DAYS)
    flows = pd.Series([100.0, 220.0], index=pd.to_datetime(["2026-01-05", "2026-01-07"]))
    path = bm.shadow_path(flows, closes)
    idx = bm.twr_index(path["value"], flows)
    # Buying more on day 3 is not performance: the index follows the price (+10%, +10%, -9%).
    assert idx.round(6).tolist() == [100.0, 110.0, 121.0, 110.0]


def test_twr_counts_sales_and_dividends_out_and_skips_empty_days():
    values = pd.Series([0.0, 100.0, 50.0, 55.0], index=DAYS)
    flows = pd.Series([100.0, -60.0], index=pd.to_datetime(["2026-01-06", "2026-01-07"]))
    idx = bm.twr_index(values, flows)
    # Day 3: 50 left + 60 taken out = 110 for 100 held -> +10%; day 4 +10%.
    assert idx.index[0] == DAYS[1]
    assert idx.round(6).tolist() == [100.0, 110.0, 121.0]
    assert bm.twr_index(pd.Series([0.0, 0.0], index=DAYS[:2]), flows).empty


def test_drawdown_from_running_peak():
    dd = bm.drawdown(pd.Series([100.0, 120.0, 90.0, 130.0]))
    assert dd.round(6).tolist() == [0.0, 0.0, -0.25, 0.0]


def test_stock_contributions_include_sold_stocks():
    tx = _tx(
        [
            (date(2026, 1, 5), 1, 10, "Buy", 100.0, 1.0),
            (date(2026, 1, 6), 1, 10, "Dividend", 2.0, None),
            (date(2026, 1, 5), 1, 11, "Buy", 50.0, 1.0),
            (date(2026, 1, 7), 1, 11, "Sell", 40.0, 1.0),
            (date(2026, 1, 7), 2, 12, "Buy", 999.0, 1.0),  # other sleeve
        ]
    )
    positions = pd.DataFrame(
        {"sleeve_id": [1], "instrument_id": [10], "units": [1.0], "value": [130.0]}
    )
    out = bm.stock_contributions(tx, 1, positions).set_index("instrument_id")
    assert out.loc[10, "gain"] == pytest.approx(32.0) and bool(out.loc[10, "held"])
    assert out.loc[11, "gain"] == pytest.approx(-10.0) and not out.loc[11, "held"]
    assert list(out.index) == [10, 11]  # best first, other sleeve left out


def test_sleeve_trades_only_stock_level_buys_and_sells():
    tx = _tx(
        [
            (date(2026, 1, 7), 1, 10, "Sell", 40.0, 1.0),
            (date(2026, 1, 5), 1, 10, "Buy", 100.0, 1.0),
            (date(2026, 1, 6), 1, 10, "Dividend", 2.0, None),
            (date(2026, 1, 6), 1, None, "Buy", 500.0, None),
        ]
    )
    out = bm.sleeve_trades(tx, 1)
    assert out["kind"].tolist() == ["Buy", "Sell"]

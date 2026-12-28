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


def test_donut_slices_fold_and_stable_colors():
    from src.ui.portfolio import page_stocks as ps

    df = pd.DataFrame(
        {"iid": range(1, 11), "ticker": [f"T{i}" for i in range(1, 11)],
         "company": "x", "value": [float(v) for v in range(10, 0, -1)]}
    )  # fmt: skip
    slices = ps.donut_slices(df)
    assert list(slices["label"]) == [f"T{i}" for i in range(1, 8)] + ["Other (3)"]
    assert slices["value"].iloc[-1] == 3 + 2 + 1
    assert slices["color"].iloc[-1] == ps.OTHER_COLOR
    # Colour follows the stock, not its rank: T1 keeps slot 1 when T2 grows past it.
    df.loc[df["ticker"] == "T2", "value"] = 50.0
    again = ps.donut_slices(df).set_index("label")["color"]
    assert again["T1"] == ps.SLICE_COLORS[0] and again["T2"] == ps.SLICE_COLORS[1]
    small = ps.donut_slices(df.head(8))
    assert len(small) == 8 and ps.OTHER_COLOR not in set(small["color"])


def test_performance_tint():
    from src.ui.portfolio import page_stocks as ps

    assert "rgba(0, 138, 23, 0.55)" in ps._perf_style(0.8)  # capped
    assert "rgba(236, 70, 71, 0.28)" in ps._perf_style(-0.25)
    assert ps._perf_style(float("nan")) == ""

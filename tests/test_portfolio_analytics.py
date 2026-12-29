"""Portfolio Tracker calculations: positions, flows / XIRR, allocation and the dynamic DCA."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.portfolio import analytics as an

INSTRUMENTS = pd.DataFrame(
    {
        "id": [1, 2, 3],
        "name": ["World ETF", "SCPI", "Gold ETC"],
        "sleeve_id": [10, 20, 30],
        "sleeve": ["Equities", "SCPI", "Gold"],
        "pricing": ["market", "manual", "market"],
        "ticker": ["W.DE", "SCPI", "G.PA"],
    }
)


def _tx(rows: list[tuple]) -> pd.DataFrame:
    cols = ["date", "account_id", "sleeve_id", "instrument_id", "kind", "amount", "quantity"]
    df = pd.DataFrame(rows, columns=cols)
    df["id"] = range(1, len(df) + 1)
    df["account"] = df["account_id"].map({1: "PEA", 2: "AV"})
    return df


def test_positions_average_cost_and_manual_value():
    tx = _tx(
        [
            (date(2026, 1, 2), 1, 10, 1, "Opening", 1000.0, 10.0),
            (date(2026, 2, 2), 1, 10, 1, "Buy", 600.0, 5.0),
            (date(2026, 3, 2), 1, 10, 1, "Sell", 500.0, 3.0),
            (date(2026, 1, 2), 2, 20, 2, "Opening", 2000.0, 10.0),
            (date(2026, 4, 1), 2, 20, 2, "Fee", 10.0, 0.05),
            (date(2026, 5, 1), 2, 20, 2, "Buy", 400.0, 2.0),
            (date(2026, 6, 1), 2, 20, 2, "Interest", 30.0, None),  # credited to the line
            (date(2026, 6, 2), 2, 20, 2, "Dividend", 25.0, None),  # paid out: value unchanged
            (date(2026, 1, 2), 2, 30, 3, "Opening", 100.0, 1.0),
            (date(2026, 2, 1), 2, 30, 3, "Sell", 120.0, 1.0),  # fully sold
            (date(2026, 2, 1), 2, 10, None, "Buy", 50.0, None),  # sleeve-level flow only
        ]
    )
    prices = pd.DataFrame({"id": [1, 3], "price": [110.0, 130.0], "price_date": [None, None]})
    vals = pd.DataFrame(
        {"account_id": [2], "instrument_id": [2], "date": [date(2026, 4, 15)], "value": [2100.0]}
    )
    pos = an.positions(tx, INSTRUMENTS, prices, vals).set_index("instrument_id")
    assert list(pos.index) == [1, 2]  # the sold gold line is gone
    world = pos.loc[1]
    assert world["units"] == pytest.approx(12.0)
    assert world["cost"] == pytest.approx(1600.0 * 12 / 15)  # average cost kept on the sale
    assert world["value"] == pytest.approx(12 * 110.0)
    scpi = pos.loc[2]
    assert scpi["units"] == pytest.approx(11.95)
    assert scpi["value"] == pytest.approx(2100.0 + 400.0 + 30.0)  # + purchase + interest
    assert scpi["price_date"] == date(2026, 4, 15)


def test_manual_line_without_quantity():
    # A whole sleeve held as one manual line: deposits / withdrawals in euros, no units.
    tx = _tx(
        [
            (date(2026, 1, 2), 2, 20, 2, "Buy", 1000.0, None),
            (date(2026, 2, 2), 2, 20, 2, "Buy", 500.0, None),
            (date(2026, 5, 2), 2, 20, 2, "Sell", 300.0, None),
        ]
    )
    no_prices = pd.DataFrame(columns=["id", "price", "price_date"])
    vals = pd.DataFrame(
        {"account_id": [2], "instrument_id": [2], "date": [date(2026, 4, 30)], "value": [1800.0]}
    )
    line = an.positions(tx, INSTRUMENTS, no_prices, vals).iloc[0]
    assert line["cost"] == pytest.approx(1200.0)  # net invested: 1000 + 500 - 300
    assert line["value"] == pytest.approx(1800.0 - 300.0)  # valuation - later withdrawal
    assert line["gain"] == pytest.approx(300.0)
    # Fully withdrawn but still valued above zero: the line stays listed.
    tx2 = _tx([(date(2026, 1, 2), 2, 20, 2, "Buy", 100.0, None),
               (date(2026, 3, 2), 2, 20, 2, "Sell", 150.0, None)])  # fmt: skip
    vals2 = pd.DataFrame(
        {"account_id": [2], "instrument_id": [2], "date": [date(2026, 3, 31)], "value": [20.0]}
    )
    assert an.positions(tx2, INSTRUMENTS, no_prices, vals2)["value"].tolist() == [20.0]


def test_manual_trade_needs_no_quantity():
    from src.portfolio.db import PortfolioDataError, Transaction

    buy = Transaction(date(2026, 1, 2), 1, 20, "Buy", 100.0, instrument_id=2)
    buy.validate(manual=True)
    with pytest.raises(PortfolioDataError):
        buy.validate()


def test_unpriced_and_unvalued_lines_are_nan():
    tx = _tx(
        [
            (date(2026, 1, 2), 1, 10, 1, "Opening", 100.0, 1.0),
            (date(2026, 1, 2), 2, 20, 2, "Opening", 100.0, 1.0),
        ]
    )
    empty_vals = pd.DataFrame(columns=["account_id", "instrument_id", "date", "value"])
    no_prices = pd.DataFrame(columns=["id", "price", "price_date"])
    pos = an.positions(tx, INSTRUMENTS, no_prices, empty_vals)
    assert pos["value"].isna().all()
    assert an.positions(tx.iloc[0:0], INSTRUMENTS, no_prices, empty_vals).empty


def test_xirr_known_cases():
    one_year = [(date(2025, 1, 1), -1000.0), (date(2026, 1, 1), 1100.0)]
    assert an.xirr(one_year) == pytest.approx(0.10, abs=1e-4)
    two = [(date(2024, 1, 1), -1000.0), (date(2025, 1, 1), -1000.0), (date(2026, 1, 1), 2100.0)]
    rate = an.xirr(two)
    t = np.array([0, 366 / 365, 731 / 365])  # 2024 is a leap year
    assert np.sum(np.array([-1000.0, -1000.0, 2100.0]) / (1 + rate) ** t) == pytest.approx(
        0, abs=1e-4
    )
    assert np.isnan(an.xirr([(date(2026, 1, 1), -100.0)]))
    assert np.isnan(an.xirr([(date(2026, 1, 1), -100.0), (date(2026, 1, 3), 110.0)]))  # < a week
    assert np.isnan(an.xirr([(date(2025, 1, 1), 100.0), (date(2026, 1, 1), 110.0)]))  # no sign


def test_sleeve_performance_flows():
    tx = _tx(
        [
            (date(2025, 1, 1), 1, 10, None, "Buy", 1000.0, None),
            (date(2025, 7, 1), 1, 10, None, "Sell", 300.0, None),  # arbitrage out
            (date(2025, 7, 1), 2, 20, None, "Buy", 300.0, None),  # arbitrage in
            (date(2025, 8, 1), 2, 20, None, "Dividend", 20.0, None),
            (date(2025, 9, 1), 2, 20, None, "Fee", 5.0, None),  # value only
            (date(2025, 12, 31), 2, 20, None, "Interest", 7.0, None),  # value only
            (date(2025, 1, 1), 1, 10, 1, "Opening", 999.0, 1.0),  # not a flow
        ]
    )
    perf = an.sleeve_performance(tx, {10: 800.0, 20: 310.0}, date(2026, 1, 1)).set_index(
        "sleeve_id"
    )
    eq = perf.loc[10]
    assert (eq["money_in"], eq["money_out"]) == (1000.0, 300.0)
    assert eq["gain"] == pytest.approx(800 + 300 - 1000)
    assert eq["total_return"] == pytest.approx(0.1)
    assert eq["annual_return"] > 0
    scpi = perf.loc[20]
    assert scpi["dividends"] == 20.0 and scpi["gain"] == pytest.approx(310 + 20 - 300)
    flows = an.portfolio_flows(tx, {10, 20})
    # The arbitrage cancels out on 1 July; the dividend leaves the portfolio.
    assert list(flows["net_flow"]) == [1000.0, -20.0]


def _alloc(values: dict[int, float], targets: dict[int, float]) -> pd.DataFrame:
    sleeves = pd.DataFrame(
        {
            "id": list(targets),
            "name": [f"S{i}" for i in targets],
            "target": list(targets.values()),
            "role": "Core",
            "risk": "Offensive",
            "in_portfolio": 1,
        }
    )
    return an.allocation(sleeves, values)


def test_allocation_drops_sold_sleeves_and_measures_gaps():
    alloc = _alloc({1: 600.0, 2: 400.0, 3: 0.0}, {1: 0.5, 2: 0.5, 3: 0.0})
    assert list(alloc["id"]) == [1, 2]  # 0% target and nothing held: history only
    assert alloc.set_index("id").loc[1, "gap_eur"] == pytest.approx(100.0)


def test_dynamic_dca_fills_gaps_then_follows_targets():
    # Shortfall 100 (S2) < DCA 300: S2 gets 100 + 200 x 50%, S1 gets 200 x 50%.
    plan = an.next_dca(_alloc({1: 600.0, 2: 400.0}, {1: 0.5, 2: 0.5}), 300.0).set_index("id")
    assert plan.loc[2, "dca"] == pytest.approx(200.0)
    assert plan.loc[1, "dca"] == pytest.approx(100.0)
    assert plan["dca"].sum() == pytest.approx(300.0)


def test_dynamic_dca_pro_rata_to_shortfalls_when_short():
    # V = 1000, targets 50/40/10: shortfalls S2 = 200, S3 = 100 (S1 overweight).
    alloc = _alloc({1: 800.0, 2: 200.0, 3: 0.0}, {1: 0.5, 2: 0.4, 3: 0.1})
    plan = an.next_dca(alloc, 150.0).set_index("id")
    assert plan.loc[1, "dca"] == 0.0
    assert plan.loc[1, "shortfall"] == pytest.approx(500.0 - 800.0)  # above target: negative
    assert plan.loc[2, "dca"] == pytest.approx(100.0)
    assert plan.loc[3, "dca"] == pytest.approx(50.0)
    assert (plan["after"] > 0).all() and plan["after"].sum() == pytest.approx(1.0)


def test_dca_edge_cases():
    balanced = _alloc({1: 500.0, 2: 500.0}, {1: 0.5, 2: 0.5})
    assert list(an.next_dca(balanced, 100.0)["dca"]) == [50.0, 50.0]
    assert an.next_dca(balanced, -10.0)["dca"].sum() == 0.0
    partial = _alloc({1: 500.0, 2: 500.0}, {1: 0.4, 2: 0.4})  # targets total 80%
    assert an.next_dca(partial, 100.0)["dca"].sum() == pytest.approx(100.0)
    assert list(an.fixed_dca(partial, 100.0)) == [50.0, 50.0]


def test_allocation_donut_groups():
    from src.ui.portfolio import common
    from src.ui.portfolio import page_allocation as pa

    targets = {i: t for i, t in enumerate([0.3, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.04, 0.01])}
    alloc = _alloc({i: 100.0 for i in targets}, targets)
    groups = pa.pie_groups(alloc)
    assert list(groups["label"]) == [f"S{i}" for i in range(10)]  # every sleeve, no "Other"
    assert groups["target"].sum() == pytest.approx(1.0)
    assert len(set(groups["color"])) == 10
    assert list(groups["color"]) == list(common.SERIES_COLORS[:10])
    assert common.series_color(16) == common.SERIES_COLORS[0]  # repeats beyond the palette

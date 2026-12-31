"""Enhanced Brown sleeve: instruments mapped to Brown assets, DCA split, bars, EUR conversion."""

from __future__ import annotations

import pandas as pd
import pytest

from src.portfolio import brown_sleeve as bs
from src.portfolio.dca_backtest import to_eur

BROWN, GOLD_SLEEVE = 2, 6
INSTRUMENTS = pd.DataFrame(
    {
        "id": [10, 11, 12, 13, 14, 20, 30],
        "name": [
            "S&P 500",
            "Nasdaq x2",
            "Gold (Brown)",
            "Energy",
            "Euro fund (Brown)",
            "Gold",
            "Old ETF",
        ],
        "isin": [
            "LU1681048804",
            "FR0010342592",
            "FR0013416716",
            "IE000J0LN0R5",
            None,
            "FR0013416716",
            "IE0000000001",
        ],
        "ticker": [
            "500.PA",
            "LQQ.PA",
            "GLDA.DE",
            "NRGW.PA",
            "EURO-FUND-BROWN",
            "GOLD.PA",
            "OLD.DE",
        ],
        "sleeve_id": [BROWN, BROWN, BROWN, BROWN, BROWN, GOLD_SLEEVE, BROWN],
    }
)
ASSETS = {
    "SPX": "LU1681048804",
    "NDX2X": "FR0010342592",
    "GOLD": "FR0013416716",
    "ENERGY": "IE000J0LN0R5",
    "CASH": "EURO-FUND-BROWN",
    "LONG_BONDS": "IE00B3VWN518",  # no such instrument in the sleeve
}


def _positions(values: dict[int, float]) -> pd.DataFrame:
    sleeve = INSTRUMENTS.set_index("id")["sleeve_id"]
    return pd.DataFrame(
        {
            "instrument_id": list(values),
            "sleeve_id": [int(sleeve[i]) for i in values],
            "value": list(values.values()),
        }
    )


def test_config_parsing_and_validation():
    cfg = bs.parse_brown_sleeve_config({"sleeve": "B", "zone": "United States", "assets": ASSETS})
    assert cfg.zone == "United States" and cfg.assets["CASH"] == "EURO-FUND-BROWN"
    with pytest.raises(ValueError):
        bs.parse_brown_sleeve_config({"sleeve": "B", "zone": "", "assets": ASSETS})
    shipped = bs.load_brown_sleeve_config()  # the committed defaults parse
    assert shipped.sleeve == "Enhanced Brown Portfolio" and shipped.assets


def test_mapping_stays_inside_the_sleeve():
    mapping = bs.map_instruments(INSTRUMENTS, BROWN, ASSETS)
    # Gold maps to the sleeve's own line (12), not the Gold sleeve's line with the same ISIN.
    assert mapping == {"SPX": 10, "NDX2X": 11, "GOLD": 12, "ENERGY": 13, "CASH": 14}
    weights = {"SPX": 0.45, "ENERGY": 0.30, "CASH": 0.15, "NDX2X": 0.10, "LONG_BONDS": 0.0}
    assert bs.missing_assets(weights, mapping) == []
    assert bs.missing_assets({**weights, "LONG_BONDS": 0.2}, mapping) == ["LONG_BONDS"]


def test_dca_fills_the_lines_below_their_weight():
    weights = {"SPX": 0.45, "ENERGY": 0.30, "CASH": 0.15, "NDX2X": 0.10, "GOLD": 0.0}
    mapping = bs.map_instruments(INSTRUMENTS, BROWN, ASSETS)
    # Sleeve worth 1,000: S&P 500 600 (above 45%), gold 200 (to avoid), old ETF 200 (unmapped).
    pos = _positions({10: 600.0, 12: 200.0, 30: 200.0, 20: 5000.0})
    plan = bs.brown_dca(pos, INSTRUMENTS, BROWN, weights, mapping, 500.0).set_index("id")
    assert plan["value"].sum() == pytest.approx(1000.0)  # the Gold sleeve's line is not counted
    assert plan.loc[12, "target"] == 0.0 and plan.loc[12, "dca"] == 0.0  # avoided, not sold
    assert plan.loc[30, "target"] == 0.0 and plan.loc[30, "dca"] == 0.0  # unmapped, kept
    assert plan.loc[10, "dca"] == 0.0  # above its weight
    # Shortfalls: energy 300, cash 150, Nasdaq x2 100 = 550 > 500 -> pro rata.
    assert plan.loc[13, "dca"] == pytest.approx(500 * 300 / 550)
    assert plan.loc[14, "dca"] == pytest.approx(500 * 150 / 550)
    assert plan["dca"].sum() == pytest.approx(500.0)
    # Nothing held yet: the money follows the weights.
    empty = bs.brown_dca(_positions({}), INSTRUMENTS, BROWN, weights, mapping, 1000.0)
    assert dict(zip(empty["id"], empty["dca"].round(6), strict=True)) == {
        10: 450.0,
        13: 300.0,
        14: 150.0,
        11: 100.0,
        12: 0.0,
    }


def test_missing_asset_weight_is_renormalised():
    weights = {"SPX": 0.5, "LONG_BONDS": 0.5}  # bonds have no instrument in the sleeve
    mapping = bs.map_instruments(INSTRUMENTS, BROWN, ASSETS)
    plan = bs.brown_dca(_positions({}), INSTRUMENTS, BROWN, weights, mapping, 100.0)
    assert plan.set_index("id").loc[10, "dca"] == pytest.approx(100.0)


def test_dca_bars_split_the_brown_sleeve():
    from src.ui.portfolio.page_allocation import BrownDetail, dca_bars, series_color

    plan = pd.DataFrame(
        {
            "id": [1, BROWN, 3, 4],
            "name": ["World", "Enhanced Brown Portfolio", "Gold", "Stock Picking"],
            "dca": [900.0, 600.0, 0.0, 300.0],
            "active": ["VGLA", "→ see the Enhanced Brown detail", "GOLD", "— split by hand —"],
        }
    )
    detail_plan = pd.DataFrame(
        {
            "id": [10, 13, 12],
            "name": ["S&P 500", "Energy", "Gold (Brown)"],
            "dca": [400.0, 200.0, 0.0],
        }
    )
    bars = dca_bars(plan, BrownDetail(BROWN, "United States", "Inflationary Boom", detail_plan, []))
    assert list(bars["label"]) == ["World", "Brown · S&P 500", "Stock Picking", "Brown · Energy"]
    colors = dict(zip(bars["label"], bars["color"], strict=True))
    assert colors["Brown · S&P 500"] == colors["Brown · Energy"] == series_color(1)
    assert colors["World"] == series_color(0) and colors["Stock Picking"] == series_color(3)
    assert bars.set_index("label").loc["Stock Picking", "buy"] == "split by hand"
    # Without the detail, the Brown sleeve is one bar.
    assert "Enhanced Brown Portfolio" in set(dca_bars(plan, None)["label"])


def test_to_eur_uses_the_last_known_rate():
    idx = pd.to_datetime(["2024-01-31", "2024-03-31"])  # 31/03/2024 is a Sunday
    usd = pd.Series([110.0, 120.0], index=idx)
    fx = pd.Series(
        [1.10, 1.20, 1.25], index=pd.to_datetime(["2024-01-31", "2024-03-29", "2024-04-02"])
    )
    eur = to_eur(usd, fx)
    assert eur.tolist() == pytest.approx([100.0, 100.0])
    early = pd.Series([50.0], index=pd.to_datetime(["2023-12-29"]))
    assert to_eur(early, fx).empty  # before the first rate: dropped


def _plan(target, value, dca) -> pd.DataFrame:
    return pd.DataFrame(
        {"id": range(len(target)), "target": target, "value": value, "dca": dca},
    )


def test_rebalancing_trades_bring_every_line_to_its_target_and_net_to_zero():
    plan = _plan([0.5, 0.3, 0.2, 0.0], [600.0, 100.0, 0.0, 300.0], [0.0, 150.0, 50.0, 0.0])
    out = bs.rebalancing_trades(plan, with_dca=True).set_index("id")
    assert out["start"].tolist() == [600.0, 250.0, 50.0, 300.0]
    assert out["target_value"].tolist() == pytest.approx([600.0, 360.0, 240.0, 0.0])
    assert out["trade"].tolist() == pytest.approx([0.0, 110.0, 190.0, -300.0])  # gold sold
    assert out["trade"].sum() == pytest.approx(0.0)  # the sales fund the purchases
    without = bs.rebalancing_trades(plan, with_dca=False).set_index("id")
    assert without["target_value"].tolist() == pytest.approx([500.0, 300.0, 200.0, 0.0])
    assert without["trade"].tolist() == pytest.approx([-100.0, 200.0, 200.0, -300.0])


def test_rebalancing_trades_without_targets_or_value_trade_nothing():
    no_target = bs.rebalancing_trades(_plan([0.0, 0.0], [100.0, 50.0], [0.0, 0.0]))
    assert (no_target["trade"] == 0).all()
    empty = bs.rebalancing_trades(_plan([0.6, 0.4], [0.0, 0.0], [0.0, 0.0]))
    assert (empty["trade"] == 0).all()


def test_rebalancing_table_actions_and_units():
    from src.ui.portfolio.page_allocation import BrownDetail, rebalancing_table

    plan = _plan([0.75, 0.25, 0.0], [500.0, 300.0, 200.0], [0.0, 0.0, 0.0])
    plan["price"] = [10.0, None, 50.0]  # the euro fund has no market price
    detail = BrownDetail(BROWN, "United States", "Inflationary Boom", plan, [])
    table = rebalancing_table(detail, with_dca=False).set_index("id")
    assert table["action"].tolist() == ["Buy", "Sell", "Sell"]
    assert table.loc[0, "units"] == pytest.approx(25.0)  # € 250 / € 10
    assert pd.isna(table.loc[1, "units"]) and table.loc[2, "units"] == pytest.approx(4.0)


def test_next_trade_text():
    from src.analytics import brown as b
    from src.ui.portfolio.page_allocation import next_trade_text

    today = pd.Timestamp("2026-12-31")
    quarterly = b.NextTrade(b.Rebalance.QUARTERLY, pd.Timestamp("2026-12-31"), "Every 3 months")
    assert next_trade_text(quarterly, today).startswith("**today**")
    later = b.NextTrade(b.Rebalance.QUARTERLY, pd.Timestamp("2027-03-31"), "Every 3 months")
    assert "Wednesday 31 March 2027" in next_trade_text(later, today)
    assert "in 90 days" in next_trade_text(later, today)
    waiting = b.NextTrade(b.Rebalance.ON_CHANGE, None, "the quadrant is still Inflationary Boom")
    assert next_trade_text(waiting, today).startswith("no trade due yet")

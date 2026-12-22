"""Agent tools of the Stock Picking Quality/Value tab (offline fakes)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.agent import picking_tools as pk
from src.agent import tools as t
from src.analytics import quality as q
from src.data import universes
from src.data.yf_client import BatchResult, FundamentalData

SP100 = {"AAPL": "Apple", "MSFT": "Microsoft", "KO": "Coca-Cola", "XOM": "Exxon"}
STOXX = {"ASML.AS": "ASML", "MC.PA": "LVMH", "OR.PA": "L'Oreal", "SAP.DE": "SAP"}
METRICS = {
    "AAPL": {"quality_score": 90, "roic_pct": 50, "earnings_growth_pct": 9},
    "MSFT": {"quality_score": 100, "roic_pct": 30, "earnings_growth_pct": 15},
    "KO": {"quality_score": 60, "roic_pct": 16, "earnings_growth_pct": 13},
    "XOM": {"quality_score": 40, "roic_pct": 10, "earnings_growth_pct": np.nan},
    "ASML.AS": {"quality_score": 100, "roic_pct": 40, "earnings_growth_pct": 20},
    "MC.PA": {"quality_score": 70, "roic_pct": 18, "earnings_growth_pct": 8},
    "OR.PA": {"quality_score": 80, "roic_pct": 20, "earnings_growth_pct": 12.5},
    "SAP.DE": {"quality_score": 75, "roic_pct": 14, "earnings_growth_pct": 25},
}


@pytest.fixture
def fake_market(monkeypatch):
    def get_universe(name):
        members = SP100 if universes.UniverseName(name) is universes.UniverseName.SP100 else STOXX
        return universes.Universe(str(name), dict(members), "live")

    def fake_fetch_many(tickers, fn, **_):
        batch = BatchResult()
        for tk in tickers:
            if fn is pk.screen_metrics and tk in METRICS:
                batch.results[tk] = {"ticker": tk, "name": tk, **METRICS[tk]}
            elif fn is pk.fetch_info and tk in {**SP100, **STOXX, "NVDA": "x"}:
                batch.results[tk] = {"shortName": {**SP100, **STOXX}.get(tk, "NVIDIA")}
            else:
                batch.failures[tk] = "not found"
        return batch

    monkeypatch.setattr(pk.universes, "get_universe", get_universe)
    monkeypatch.setattr(pk, "fetch_many", fake_fetch_many)


def ctx() -> t.AgentContext:
    return t.AgentContext(picking_pool={"AAPL": "Apple", "MSFT": "Microsoft"})


def test_screen_by_roic_and_growth_on_the_sp100(fake_market):
    c = ctx()
    out = pk.screen_quality_stocks(c, min_roic=15, min_earnings_growth=12)
    assert out["universe"] == "S&P 100" and out["screened"] == 4
    assert [s["ticker"] for s in out["stocks"]] == ["MSFT", "KO"]  # ranked by Quality Score
    assert not c.picking_pool_changed  # nothing applied unless asked


def test_screen_europe_and_country_then_apply(fake_market):
    c = ctx()
    europe = pk.screen_quality_stocks(c, universe="Europe", min_roic=15, top_n=2)
    assert europe["universe"] == "Euro Stoxx 50"
    assert [s["ticker"] for s in europe["stocks"]] == ["ASML.AS", "OR.PA"]
    france = pk.screen_quality_stocks(c, universe="France", min_roic=15, apply_to_pool=True)
    assert france["universe"].endswith("France")
    assert [s["ticker"] for s in france["stocks"]] == ["OR.PA", "MC.PA"]
    assert c.picking_pool_changed and list(c.picking_pool_override) == ["OR.PA", "MC.PA"]


def test_missing_metric_fails_a_criterion_and_unknown_universe_errors(fake_market):
    out = pk.screen_quality_stocks(ctx(), min_earnings_growth=0)
    assert "XOM" not in [s["ticker"] for s in out["stocks"]]  # growth unknown
    with pytest.raises(pk.PickingToolError, match="Unknown universe"):
        pk.screen_quality_stocks(ctx(), universe="Japan")


def test_no_match_leaves_the_pool_unchanged(fake_market):
    c = ctx()
    out = pk.screen_quality_stocks(c, min_roic=99, apply_to_pool=True)
    assert out["matching"] == 0 and not c.picking_pool_changed


def test_update_pool_actions(fake_market):
    c = ctx()
    out = pk.update_stock_picking_pool(c, "add", ["NVDA", "ZZZZ"])
    assert out["added"] == ["NVDA"] and out["invalid_or_not_found"] == ["ZZZZ"]
    assert list(c.picking_pool_override) == ["AAPL", "MSFT", "NVDA"]
    pk.update_stock_picking_pool(c, "remove", "MSFT")
    assert list(c.picking_pool_override) == ["AAPL"]
    pk.update_stock_picking_pool(c, "replace", ["KO", "ASML.AS"])
    assert list(c.picking_pool_override) == ["KO", "ASML.AS"]
    pk.update_stock_picking_pool(c, "reset")
    assert c.picking_pool_changed and c.picking_pool_override is None
    with pytest.raises(pk.PickingToolError):
        pk.update_stock_picking_pool(c, "replace", [])


def test_tools_are_registered_and_errors_are_returned_as_json(fake_market):
    box = t.Toolbox(ctx())
    assert {"update_stock_picking_pool", "screen_quality_stocks"} <= set(box.names)
    out = json.loads(box.execute("screen_quality_stocks", {"universe": "Mars"}))
    assert "Unknown universe" in out["error"]
    out = json.loads(box.execute("screen_quality_stocks", {"min_roic": 15, "bogus": 1}))
    assert out["matching"] == 3


def test_earnings_growth_cagr():
    def fd(values):
        dates = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])
        income = pd.DataFrame([values], index=["Net Income"], columns=dates)
        return FundamentalData("X", income_annual=income)

    assert q.earnings_growth_pct(fd([133.1, 121, 110, 100])) == pytest.approx(10, abs=0.05)
    assert np.isnan(q.earnings_growth_pct(fd([150, 120, 80, -10])))  # from a loss: NaN
    assert np.isnan(q.earnings_growth_pct(FundamentalData("X")))

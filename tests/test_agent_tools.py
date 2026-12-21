import json

import numpy as np
import pandas as pd
import pytest

from src.agent import prompts
from src.agent import tools as t
from src.agent.mcp_client import McpTool, McpToolbox
from src.analytics import opportunity as op
from src.analytics import quality as q
from src.data.yf_client import parse_news_item


def quality_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            q.COL_TICKER: ["AAA", "BBB", "CCC"],
            q.COL_NAME: ["Alpha", "Beta", "Gamma"],
            q.COL_SECTOR: ["Technology", "Healthcare", "Technology"],
            q.COL_SCORE: [90.0, 70.0, 40.0],
            q.COL_ROIC: [30.0, np.nan, 9.0],
            q.COL_FCF_MARGIN: [25.0, 12.0, 5.0],
            q.COL_OP_MARGIN: [35.0, 20.0, 8.0],
            q.COL_NET_MARGIN: [28.0, 15.0, 4.0],
            q.COL_MARGIN_TREND: [1.0, 0.0, -1.0],
            q.COL_NET_DEBT_EBITDA: [-0.5, 1.0, 3.0],
        }
    )


def opportunity_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            op.COL_TICKER: ["AAA", "BBB", "CCC"],
            op.COL_NAME: ["Alpha", "Beta", "Gamma"],
            op.COL_SCORE: [40.0, 80.0, 90.0],
            op.COL_TREND: [op.UPTREND_LABEL, op.UPTREND_LABEL, op.DOWNTREND_LABEL],
            op.COL_ZSCORE: [0.5, -1.2, -2.0],
            op.COL_RSI: [55.0, 35.0, 25.0],
            op.COL_UPSIDE: [20.0, 45.0, 60.0],
            op.COL_PE_TRAILING: [25.0, 18.0, np.nan],
            op.COL_PEG: [1.5, 0.9, 1.5],
        }
    )


MACRO = {
    "region": "United States",
    "as_of": "2026-12-19",
    "current_regime": "Inflationary Bust",
    "months_in_current_regime": 10,
    "previous_regime": "Inflationary Boom",
    "growth_axis_pct_vs_7y_ma": -25.7,
    "inflation_axis_pct_vs_7y_ma": 44.0,
    "favored_assets": ["Gold", "Cash"],
}


@pytest.fixture
def ctx() -> t.AgentContext:
    return t.AgentContext(
        quality_table=quality_table(),
        opportunity_table=opportunity_table(),
        macro_summary=MACRO,
        universe_name="Test Universe",
    )


def run(ctx: t.AgentContext, name: str, **args) -> dict:
    return json.loads(t.Toolbox(context=ctx).execute(name, args))


def test_to_jsonable():
    value = {
        "a": np.float64(1.23456),
        "b": float("nan"),
        "c": [np.int64(3), pd.Timestamp("2026-01-02")],
    }
    assert t.to_jsonable(value) == {"a": 1.23, "b": None, "c": [3, "2026-01-02"]}


def test_snapshot_quality_with_filters(ctx):
    out = run(ctx, "get_current_screener_snapshot", view="quality", top_n="2")
    assert [r["Ticker"] for r in out["rows"]] == ["AAA", "BBB"]
    assert out["rows"][1][q.COL_ROIC] is None  # NaN -> null
    out = run(ctx, "get_current_screener_snapshot", view="quality", filters={"sector": "tech"})
    assert [r["Ticker"] for r in out["rows"]] == ["AAA", "CCC"]
    out = run(ctx, "get_current_screener_snapshot", view="quality", filters={"min_roic": 10})
    assert [r["Ticker"] for r in out["rows"]] == ["AAA"]


def test_snapshot_opportunity_and_errors(ctx):
    out = run(
        ctx, "get_current_screener_snapshot", view="opportunity", filters={"trend": "uptrend"}
    )
    assert [r["Ticker"] for r in out["rows"]] == ["BBB", "AAA"]
    assert "error" in run(ctx, "get_current_screener_snapshot", view="macro")
    empty = t.AgentContext()
    assert "not been loaded" in run(empty, "get_current_screener_snapshot", view="quality")["error"]


def test_cross_reference(ctx):
    out = run(ctx, "cross_reference_quality_and_value", min_quality=60, min_opportunity=50)
    assert [m["Ticker"] for m in out["matches"]] == ["BBB"]
    assert out["macro_context"]["current_regime"] == "Inflationary Bust"
    out = run(ctx, "cross_reference_quality_and_value", min_quality=0, min_opportunity=0)
    assert out["count"] == 3 and out["matches"][0]["Ticker"] == "BBB"  # 70 + 80 ranks first


def test_toolbox_drops_invented_args_and_reports_errors(ctx):
    out = run(ctx, "get_current_screener_snapshot", view="quality", hallucinated=True)
    assert out["view"] == "Quality"
    assert "Unknown tool" in run(ctx, "nope")["error"]
    assert (
        "Invalid Yahoo Finance ticker"
        in run(ctx, "get_ticker_news", ticker="not a ticker")["error"]
    )
    assert "error" in run(ctx, "get_price_performance", ticker="AAPL", period="7w")
    assert "error" in run(ctx, "analyze_single_ticker")  # missing required arg


def test_region_resolution():
    assert t._resolve_region("europe") == "Eurozone"
    assert t._resolve_region("GLOBAL") == "Global"
    assert t._resolve_region(None) == "United States"
    with pytest.raises(t.ToolInputError):
        t._resolve_region("Mars")


def test_price_performance_math():
    idx = pd.bdate_range("2025-01-01", periods=400)
    close = pd.Series(100.0, index=idx)
    close.iloc[-40:] = np.linspace(100, 80, 40)  # last ~2 months: -20%
    close.iloc[-10] = 70.0  # one crash day then rebound
    bench = pd.Series(np.linspace(100, 105, 400), index=idx)
    out = t.price_performance(pd.DataFrame({"Close": close}), "3mo", bench)
    assert out["return_pct"] == pytest.approx(-20.0)
    assert out["period_low"]["price"] == 70.0
    assert out["worst_days"][0]["date"] == idx[-10]
    assert out["max_drawdown_pct"] == pytest.approx(-30.0)
    assert out["relative_performance_pp"] == pytest.approx(
        out["return_pct"] - out["benchmark_return_pct"]
    )
    assert out["pct_vs_ma200"] < 0
    assert "regression_channel" in out
    with pytest.raises(t.ToolInputError):
        t.price_performance(pd.DataFrame({"Close": close.iloc[:3]}), "1mo")


def test_mcp_tools_are_exposed_and_routed(ctx):
    class FakeMcp(McpToolbox):
        def call(self, name, args):
            return f"called {name} {args}"

    mcp = FakeMcp(tools=[McpTool("web", "search", "Search", {"type": "object", "properties": {}})])
    box = t.Toolbox(context=ctx, mcp=mcp)
    assert box.has_web and "web_search" in box.names
    assert box.ollama_tools()[-1]["function"]["name"] == "web_search"
    assert box.execute("web_search", {"query": "x"}) == "called web_search {'query': 'x'}"
    assert not t.Toolbox(context=ctx).has_web


def test_parse_news_item_formats():
    modern = {
        "content": {
            "title": " Big news ",
            "summary": "Sum",
            "pubDate": "2026-12-21T10:00:00Z",
            "provider": {"displayName": "Reuters"},
            "canonicalUrl": {"url": "https://example.com/a"},
        }
    }
    assert parse_news_item(modern) == {
        "title": "Big news",
        "publisher": "Reuters",
        "published": "2026-12-21T10:00:00Z",
        "summary": "Sum",
        "url": "https://example.com/a",
    }
    legacy = {"title": "Old", "publisher": "AP", "link": "https://x", "providerPublishTime": 0}
    parsed = parse_news_item(legacy)
    assert parsed["publisher"] == "AP" and parsed["url"] == "https://x"
    assert parsed["published"].startswith("1970-01-01")
    assert parse_news_item({"content": {"title": ""}}) is None


def test_prompts(ctx):
    md = prompts.context_markdown(ctx)
    assert "Quality screener (top 10 of 3)" in md and "| AAA | Alpha | 90.0 |" in md
    assert "N/A" in md and "Inflationary Bust" in md
    assert prompts.context_markdown(t.AgentContext()) == "_No screener data loaded yet._"
    assert "web_search" in prompts.tool_system_prompt(ctx, web_enabled=True)
    assert "web search is disabled" in prompts.tool_system_prompt(ctx, web_enabled=False)
    assert "cannot call tools" in prompts.context_system_prompt(ctx)


@pytest.fixture
def fake_yahoo(monkeypatch):
    """Known tickers validate; anything else fails like an unknown Yahoo symbol."""
    known = {"NVDA": "NVIDIA", "ASML.AS": "ASML Holding", "MC.PA": "LVMH", "AAA": "Alpha"}

    def fake_fetch_many(tickers, fn, **_):
        from src.data.yf_client import BatchResult

        batch = BatchResult()
        for tk in tickers:
            if tk in known:
                batch.results[tk] = {"shortName": known[tk]}
            else:
                batch.failures[tk] = "not found"
        return batch

    monkeypatch.setattr(t, "fetch_many", fake_fetch_many)


def watch_ctx() -> t.AgentContext:
    return t.AgentContext(personal_watchlist={"AAA": "Alpha", "BBB": "Beta"})


def test_session_watchlist_replace(fake_yahoo):
    ctx = watch_ctx()
    out = run(
        ctx, "update_session_watchlist", action="replace", tickers=["nvda", "ASML.AS", "ZZZZ"]
    )
    assert out["status"] == "ok" and out["invalid_or_not_found"] == ["ZZZZ"]
    assert ctx.watchlist_changed
    assert ctx.watchlist_override == {"NVDA": "NVIDIA", "ASML.AS": "ASML Holding"}
    assert set(out["removed"]) == {"AAA", "BBB"}


def test_session_watchlist_add_remove_reset(fake_yahoo):
    ctx = watch_ctx()
    run(ctx, "update_session_watchlist", action="add", tickers="MC.PA, AAA")
    assert ctx.watchlist_override == {"AAA": "Alpha", "BBB": "Beta", "MC.PA": "LVMH"}

    ctx = watch_ctx()
    out = run(ctx, "update_session_watchlist", action="remove", tickers=["BBB"])
    assert ctx.watchlist_override == {"AAA": "Alpha"} and out["removed"] == ["BBB"]

    ctx = watch_ctx()
    run(ctx, "update_session_watchlist", action="reset")
    assert ctx.watchlist_changed and ctx.watchlist_override is None


def test_session_watchlist_guards(fake_yahoo):
    ctx = watch_ctx()
    assert "error" in run(ctx, "update_session_watchlist", action="remove", tickers=["AAA", "BBB"])
    assert "error" in run(ctx, "update_session_watchlist", action="replace", tickers=["ZZZZ"])
    assert "error" in run(ctx, "update_session_watchlist", action="replace", tickers=[])
    assert "error" in run(ctx, "update_session_watchlist", action="delete_all", tickers=["AAA"])
    assert not ctx.watchlist_changed  # nothing applied on errors

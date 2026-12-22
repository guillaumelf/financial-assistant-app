"""Point-in-time Quality Scores, S&P 500 history, point-in-time S&P 100 and the sell rule
(offline, synthetic data)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.analytics import picking_strategy as ps
from src.analytics import quality_history as qh
from src.analytics import stock_picking as sp
from src.data import index_history as ih
from tests.test_stock_picking import CFG, dip_then_rebound, synthetic_market

# ---------------------------------------------------------------------------
# S&P 500 membership
# ---------------------------------------------------------------------------


def test_membership_intervals_from_current_list_and_changes():
    current = pd.DataFrame(
        {
            "ticker": ["AAA", "NEW"],
            "name": ["Alpha", "Newco"],
            "sub_industry": ["Software", "Banks"],
            "cik": [1, 2],
            "added": pd.to_datetime(["1990-01-01", "2015-06-01"]),
        }
    )
    changes = pd.DataFrame(
        {
            "date": pd.to_datetime(["2012-03-01", "2015-06-01"]),
            "added": ["OLD", "NEW"],
            "removed": ["GONE", "OLD"],
            "removed_name": ["Gone Corp", "Old Inc"],
        }
    )
    m = ih.Membership(ih.build_intervals(current, changes), {}, {})
    assert set(m.members(pd.Timestamp("2010-01-01"))) == {"AAA", "GONE"}
    assert set(m.members(pd.Timestamp("2013-01-01"))) == {"AAA", "OLD"}
    assert set(m.members(pd.Timestamp("2020-01-01"))) == {"AAA", "NEW"}


def test_parse_wikipedia_tables():
    cur = pd.DataFrame(
        {
            "Symbol": ["BRK.B", "AAPL"],
            "Security": ["Berkshire", "Apple"],
            "GICS Sector": ["Financials", "IT"],
            "GICS Sub-Industry": ["Multi-Sector Holdings", "Tech Hardware"],
            "Date added": ["1957-03-04", "1982-11-30"],
            "CIK": [1067983, 320193],
        }
    )
    out = ih.parse_current(cur)
    assert list(out["ticker"]) == ["BRK-B", "AAPL"] and out["cik"].iloc[1] == 320193
    ch = pd.DataFrame(
        [["June 1, 2020", "X", "Xco", np.nan, np.nan, "r", "[1]"]],
        columns=list("abcdefg"),
    )
    parsed = ih.parse_changes(ch)
    assert parsed["added"].iloc[0] == "X" and parsed["removed"].isna().all()


# ---------------------------------------------------------------------------
# EDGAR facts -> point-in-time scores
# ---------------------------------------------------------------------------


def fact_rows(concept_values: dict, year: int, accn: str, filed: str) -> dict:
    """10-K facts for fiscal ``year`` (calendar) reported by filing ``accn``."""
    out: dict[str, list] = {}
    start, end = f"{year}-01-01", f"{year}-12-31"
    for concept, val in concept_values.items():
        flow = concept not in {
            "StockholdersEquity",
            "LongTermDebt",
            "CashAndCashEquivalentsAtCarryingValue",
            "Assets",
        }
        out.setdefault(concept, []).append([start if flow else None, end, val, accn, "10-K", filed])
    return out


def merge(*parts: dict) -> dict:
    out: dict[str, list] = {}
    for part in parts:
        for k, rows in part.items():
            out.setdefault(k, []).extend(rows)
    return out


GREAT = {  # ROIC ~ 37.5%, FCF margin 30%, op margin 40%, net cash -> score 100
    "Revenues": 1000.0,
    "OperatingIncomeLoss": 400.0,
    qh.PRETAX[0]: 400.0,
    "NetIncomeLoss": 300.0,
    "DepreciationDepletionAndAmortization": 50.0,
    "StockholdersEquity": 900.0,
    "LongTermDebt": 100.0,
    "CashAndCashEquivalentsAtCarryingValue": 200.0,
    "Assets": 2000.0,
    "NetCashProvidedByUsedInOperatingActivities": 350.0,
    "PaymentsToAcquirePropertyPlantAndEquipment": 50.0,
}
POOR = {
    **GREAT,
    "OperatingIncomeLoss": 50.0,
    "NetIncomeLoss": 30.0,
    "NetCashProvidedByUsedInOperatingActivities": 60.0,
}
POOR[
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
] = 50.0
POOR["LongTermDebt"] = 900.0


def test_replay_keeps_each_filing_point_in_time():
    facts = merge(
        fact_rows(GREAT, 2020, "a1", "2021-02-15"),
        fact_rows(POOR, 2021, "a2", "2022-02-15"),
        # the 2022 report restates 2021 (comparative year) and reports 2022
        fact_rows({"NetIncomeLoss": 35.0}, 2021, "a3", "2023-02-15"),
        fact_rows(POOR, 2022, "a3", "2023-02-15"),
    )
    snaps = qh.replay_annual_filings(facts)
    assert [d.date().isoformat() for d, _ in snaps] == ["2021-02-15", "2022-02-15", "2023-02-15"]
    assert sorted(snaps[0][1]) == ["2020-12-31"]  # nothing from the future
    assert snaps[1][1]["2021-12-31"]["NetIncomeLoss"] == 30.0
    assert snaps[2][1]["2021-12-31"]["NetIncomeLoss"] == 35.0  # restated later


def test_edgar_history_scores_like_the_screener():
    facts = merge(
        fact_rows(GREAT, 2020, "a1", "2021-02-15"), fact_rows(POOR, 2021, "a2", "2022-02-15")
    )
    hist = qh.edgar_history("XYZ", facts, "Software")
    assert list(hist.index) == [pd.Timestamp("2021-02-16"), pd.Timestamp("2022-02-16")]
    first, second = hist.iloc[0], hist.iloc[1]
    assert first["quality_score"] == 100
    assert first["roic_pct"] == pytest.approx(400 * 0.75 / (900 + 100 - 200) * 100)
    assert first["fcf_margin_pct"] == pytest.approx(30.0)
    assert first["net_debt_to_ebitda"] < 0  # net cash
    assert second["quality_score"] < 60
    assert second["earnings_growth_pct"] == pytest.approx(-90.0, abs=0.5)
    # banks: no ROIC / leverage score
    bank = qh.edgar_history("BNK", facts, "Diversified Banks")
    assert np.isnan(bank.iloc[0]["roic_pct"])


def test_yahoo_rows_debt_and_ebit_fallbacks():
    rows = qh.yahoo_rows(
        {
            "LongTermDebtNoncurrent": 80.0,
            "LongTermDebtCurrent": 20.0,
            "OperatingLeaseLiability": 10.0,
            "OperatingIncomeLoss": 70.0,
            "Revenues": 500.0,
            "RevenueFromContractWithCustomerExcludingAssessedTax": 520.0,
        }
    )
    assert rows["balance"]["Total Debt"] == 110.0
    assert rows["income"]["EBIT"] == 70.0  # no pre-tax income: operating income
    assert rows["income"]["Total Revenue"] == 520.0  # largest revenue concept
    assert np.isnan(rows["income"]["EBITDA"])  # no D&A


def test_asof_ignores_the_future_and_stale_reports():
    hist = qh.history_frame(
        [(pd.Timestamp("2020-03-01"), pd.Timestamp("2019-12-31"), {"quality_score": 80})], "x"
    )
    assert qh.asof(hist, pd.Timestamp("2020-02-28")) is None
    assert qh.asof(hist, pd.Timestamp("2020-03-01"))["quality_score"] == 80
    assert qh.asof(hist, pd.Timestamp("2022-01-01")) is None  # > 18 months old


# ---------------------------------------------------------------------------
# Point-in-time S&P 100
# ---------------------------------------------------------------------------


def test_split_adjusted_share_counts():
    # Apple-like: 7:1 in 2014 and 4:1 in 2020; filings mix original and restated counts
    splits = pd.Series([7.0, 4.0], index=pd.to_datetime(["2014-06-30", "2020-08-31"]))
    s = pd.Series(
        [900.0, 6400.0, 5800.0, 4700.0, 18600.0, 16000.0],
        index=pd.to_datetime(
            ["2013-03-31", "2013-06-30", "2015-03-31", "2019-03-31", "2019-09-30", "2022-03-31"]
        ),
    )
    out = qh.split_adjust_shares(s, splits)
    assert list(out) == [25200.0, 25600.0, 23200.0, 18800.0, 18600.0, 16000.0]
    # a reverse split (GE 1:8) and no split at all
    ge = pd.Series([10600.0, 1090.0], index=pd.to_datetime(["2015-12-31", "2022-12-31"]))
    rev = pd.Series([0.125], index=pd.to_datetime(["2021-08-31"]))
    assert list(qh.split_adjust_shares(ge, rev)) == [1325.0, 1090.0]
    assert list(qh.split_adjust_shares(ge, None)) == [10600.0, 1090.0]
    # a count tagged in thousands by mistake
    nv = pd.Series([0.55, 550.0, 560.0], index=pd.to_datetime(["2009", "2010", "2011"]))
    assert list(qh.split_adjust_shares(nv, None)) == [550.0, 550.0, 560.0]


def test_top_by_market_cap_one_ticker_per_company():
    idx = pd.to_datetime(["2020-01-31"])
    caps = pd.DataFrame({"GOOG": [10.5], "GOOGL": [10.0], "B": [5.0], "C": [1.0]}, index=idx)
    out = qh.top_by_market_cap(
        caps,
        lambda d: ["GOOG", "GOOGL", "B", "C"],
        {"GOOG": 1, "GOOGL": 1, "B": 2, "C": 3},
        2,
        prefer=["GOOGL"],
    )
    assert out[idx[0]] == ["GOOGL", "B"]


def test_market_caps_use_public_share_counts_only():
    closes = pd.DataFrame(
        {"A": [10.0, 10.0, 10.0]}, index=pd.to_datetime(["2020-03-31", "2020-04-30", "2020-05-31"])
    )
    shares = {1: pd.Series([5.0], index=pd.to_datetime(["2020-03-31"]))}
    closes["B"] = 2.0
    later = pd.Series([5.0, 8.0], index=pd.to_datetime(["2020-03-31", "2020-04-30"]))
    caps = qh.market_caps(closes, {"A": 1, "B": 2}, {1: shares[1], 2: later}, {"B": 1.0})
    assert list(caps["A"]) == [50.0, 50.0, 50.0]  # first known count used before it is public
    assert list(caps["B"]) == [10.0, 10.0, 10.0]  # the April count is public mid-June only
    fallback = qh.market_caps(closes, {"A": 1, "C": 3}, {}, {"C": 4.0})
    assert "A" not in fallback and fallback.empty


def test_share_history_priority_and_predecessors():
    diluted = [{10: ["2016-03-31", 300.0]}, {10: ["2016-06-30", 300.0]}]
    basic = [{20: ["2016-03-31", 50.0]}, {10: ["2015-03-31", 298.0]}, {10: ["2016-04-10", 1.0]}]
    old = [{30: ["2012-03-31", 290.0]}, {30: ["2013-03-31", 295.0]}]
    out = qh.shares_history([diluted, basic, old], {10: [30]})
    # Google's history first; the basic count fills 2015; diluted wins near its own dates
    assert list(out[10]) == [290.0, 295.0, 298.0, 300.0, 300.0]  # (2016-04-10 basic dropped)
    assert list(out[20]) == [50.0]


# ---------------------------------------------------------------------------
# Eligibility and the sell rule
# ---------------------------------------------------------------------------


def hist(points: list[tuple[str, float, float]]) -> pd.DataFrame:
    return qh.history_frame(
        [
            (
                pd.Timestamp(d),
                pd.Timestamp(d) - pd.Timedelta(days=60),
                {"quality_score": s, "roic_pct": r},
            )
            for d, s, r in points
        ],
        "test",
    )


def test_eligibility_ranks_top_n_and_flags_sales():
    cal = pd.bdate_range("2020-01-01", "2020-12-31")
    histories = {
        "A": hist([("2020-01-01", 100, 50)]),
        "B": hist([("2020-01-01", 100, 20)]),
        "C": hist([("2020-01-01", 80, 90), ("2020-07-01", 40, 5)]),
        "D": hist([("2020-01-01", 90, 30)]),
    }
    members = pd.DataFrame(True, index=cal, columns=list(histories))
    members.loc[:, "D"] = False  # not in the universe
    rule = qh.QualityRule(top_n=2, min_quality_score=60)
    buy, sell = qh.eligibility(cal, histories, members, rule)
    assert set(buy.columns[buy.iloc[0]]) == {"A", "B"}  # score first, then ROIC
    wide = qh.QualityRule(top_n=3, min_quality_score=60, min_roic=25)
    buy, sell = qh.eligibility(cal, histories, members, wide)
    assert set(buy.columns[buy.iloc[0]]) == {"A", "C"}
    assert not buy.loc["2020-07-01", "C"] and sell.loc["2020-07-01", "C"]
    assert not sell.loc["2020-06-30", "C"]


def longer_rebound() -> pd.Series:
    """The dip-then-rebound path, followed by 30 more rising days (the buy comes first)."""
    close = dip_then_rebound()
    days = pd.bdate_range(close.index[-1] + pd.offsets.BDay(1), periods=30)
    return pd.concat([close, pd.Series(close.iloc[-1] + 0.5 * np.arange(1, 31), index=days)])


def test_simulation_sells_with_tax_on_the_gain_and_carries_losses():
    cfg = dataclasses.replace(CFG, channel_days=200)
    close = longer_rebound()
    market = synthetic_market(close)
    cal = close.index
    sell = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    sell.loc[cal[-20] :, "AAA"] = True
    buyable = ~sell
    res = sp.simulate(market, cfg, cal[0], cal[-1], buyable=buyable, sell=sell)
    s = res.strategies["lower_1std"]
    sales = s.trades[s.trades["side"] == sp.SELL]
    assert len(sales) == 1 and sales["ticker"].iloc[0] == "AAA"
    sale = sales.iloc[0]
    assert sale["date"] == cal[-19]  # next close after the flag
    assert s.holdings["AAA"] == 0.0
    if sale["gain_usd"] > 0:
        assert sale["tax_usd"] == pytest.approx(CFG.tax_rate * sale["gain_usd"])
    later = s.trades[(s.trades["side"] == sp.BUY) & (s.trades["date"] > sale["date"])]
    assert "AAA" not in set(later["ticker"])  # no longer buyable
    assert res.metrics().loc[s.label, "sells"] == 1


def test_loss_carryforward_offsets_later_gains():
    book = sp._Book(["X", "Y"])
    book.shares[:] = [10.0, 10.0]
    book.basis[:] = [1000.0, 1000.0]
    loss = sp._sell(book, 0, 50.0, "USD", 1.0, CFG, 0.3)  # sold for ~500: loss
    assert loss["tax"] == 0.0 and book.loss_carryforward == pytest.approx(-loss["gain"])
    gain = sp._sell(book, 1, 200.0, "USD", 1.0, CFG, 0.3)  # ~ +1000 gain
    assert gain["tax"] == pytest.approx(0.3 * (gain["gain"] + loss["gain"]))
    assert book.loss_carryforward == 0.0


def test_delisted_lines_are_sold_at_their_last_close():
    cfg = dataclasses.replace(CFG, channel_days=200)
    close = longer_rebound()
    market = synthetic_market(close)
    prices = market.price_usd.copy()
    prices.iloc[-20:, 0] = np.nan  # AAA stops trading
    market = dataclasses.replace(market, price_usd=prices)
    res = sp.simulate(market, cfg, close.index[0], close.index[-1])
    trades = res.strategies["lower_1std"].trades
    sold = trades[trades["side"] == sp.SELL]
    assert list(sold["reason"]) == ["No longer quoted"]
    assert sold["price_usd"].iloc[0] == pytest.approx(close.iloc[-21])


# ---------------------------------------------------------------------------
# Strategy settings
# ---------------------------------------------------------------------------


def test_default_settings_and_changes():
    s = ps.StrategySettings.default(CFG)
    assert (s.mode, s.universe, s.rule.top_n, s.rule.min_quality_score) == (
        "quality_top",
        "sp100",
        20,
        60,
    )
    assert s.apply(CFG).channel_days == 756
    t = s.with_changes(top_n=10, min_roic=15.0, rsi_threshold=35, universe="sp500")
    assert t.rule.top_n == 10 and t.rule.min_roic == 15.0 and t.universe == "sp500"
    assert "ROIC % >= 15" in t.summary()
    with pytest.raises(ps.StrategySettingsError):
        s.with_changes(top_n=0)
    with pytest.raises(ps.StrategySettingsError):
        s.with_changes(universe="nikkei")


def test_plan_universe_uses_the_previous_month_end():
    plan = ps.QualityPlan(
        histories={},
        names={},
        source="x",
        rankings={pd.Timestamp("2020-01-31"): ["A"], pd.Timestamp("2020-02-29"): ["B"]},
    )
    assert plan.universe_on(pd.Timestamp("2020-02-29")) == ["A"]
    assert plan.universe_on(pd.Timestamp("2020-03-02")) == ["B"]
    assert plan.universe_on(pd.Timestamp("2020-01-15")) == []


def test_share_classes_are_deduplicated():
    h = hist([("2020-01-01", 90, 30)])
    other = hist([("2020-01-01", 70, 12)])
    keep = ps.dedupe_share_classes(
        {"GOOG": h, "GOOGL": h.copy(), "X": other}, ["GOOG", "GOOGL", "X"], ("GOOGL",)
    )
    assert keep == ["GOOGL", "X"]


def test_edgar_history_disk_cache(tmp_path, monkeypatch):
    facts = merge(
        fact_rows(GREAT, 2020, "a1", "2021-02-15"), fact_rows(POOR, 2021, "a2", "2022-02-15")
    )
    first = qh.edgar_history("AAA", facts, None, tmp_path)
    assert (tmp_path / "history_AAA.json").exists()
    calls = []
    monkeypatch.setattr(qh, "score_fundamentals", lambda fd: calls.append(fd) or {})
    again = qh.edgar_history("AAA", facts, None, tmp_path)
    assert calls == []  # served from the cache
    pd.testing.assert_frame_equal(first, again, check_freq=False)
    changed = merge(facts, fact_rows(POOR, 2022, "a3", "2023-02-15"))
    qh.edgar_history("AAA", changed, None, tmp_path)
    assert calls  # new facts: recomputed


def test_point_in_time_pe_vs_median_and_valuation_gate():
    months = pd.date_range("2015-01-31", periods=40, freq="ME")
    caps = pd.DataFrame({"A": np.r_[np.full(30, 1000.0), np.full(10, 2000.0)]}, index=months)
    hist = qh.history_frame(  # one annual report a year (older ones go stale)
        [
            (pd.Timestamp(f"{y}-03-01"), pd.Timestamp(f"{y - 1}-12-31"), {"net_income": 100.0})
            for y in range(2014, 2019)
        ],
        "SEC EDGAR",
    )
    pe, ratio = qh.pe_vs_median(caps, {"A": hist})
    assert pe["A"].iloc[0] == 10.0
    assert np.isnan(ratio["A"].iloc[22])  # under 2 years of history: no median
    assert ratio["A"].iloc[29] == 1.0 and ratio["A"].iloc[-1] == 2.0  # P/E doubled
    # a month-end value is only used from the next month on
    cal = pd.bdate_range("2017-06-01", "2017-08-31")
    daily = qh.monthly_on_calendar(ratio, cal)
    assert daily.loc["2017-06-30", "A"] == ratio.loc["2017-05-31", "A"]
    assert daily.loc["2017-07-03", "A"] == ratio.loc["2017-06-30", "A"]
    # the gate blocks the top-N stock when it is too expensive, never the sell rule
    hist_ok = qh.history_frame(
        [(pd.Timestamp("2017-03-01"), pd.Timestamp("2016-12-31"), {"quality_score": 80.0})], "x"
    )
    members = pd.DataFrame(True, index=cal, columns=["A"])
    gate = pd.DataFrame({"A": np.where(cal < pd.Timestamp("2017-07-15"), 0.9, 1.5)}, index=cal)
    rule = qh.QualityRule(top_n=1, max_pe_vs_median=1.0)
    buy, sell = qh.eligibility(cal, {"A": hist_ok}, members, rule, gate)
    assert buy.loc["2017-07-14", "A"] and not buy.loc["2017-07-17", "A"]
    assert not sell.any().any()
    buy_free, _ = qh.eligibility(cal, {"A": hist_ok}, members, qh.QualityRule(top_n=1), gate)
    assert buy_free["A"].all()
    # filters come before the ranking: a cheaper, lower-ranked stock takes the free seat
    hist_b = qh.history_frame(
        [(pd.Timestamp("2017-03-01"), pd.Timestamp("2016-12-31"), {"quality_score": 70.0})], "x"
    )
    both = pd.DataFrame(True, index=cal, columns=["A", "B"])
    gate_ab = gate.assign(B=0.8)
    buy, _ = qh.eligibility(cal, {"A": hist_ok, "B": hist_b}, both, rule, gate_ab)
    assert buy.loc["2017-07-14"].tolist() == [True, False]  # A cheap enough: A is the top 1
    assert buy.loc["2017-07-17"].tolist() == [False, True]  # A too expensive: B moves up


def test_recommendation_labels():
    from src.analytics import picking_strategy as ps

    rule = qh.QualityRule()
    rec = lambda row, r=rule: ps.recommendation(row, r, [1.0, 2.0], 30.0)  # noqa: E731
    assert rec({"channel_z": -2.4, "rsi": 41}).startswith(ps.REC_BUY)
    assert "-2 std" in rec({"channel_z": -2.4, "rsi": 41})
    assert "-1 std" in rec({"channel_z": -1.3, "rsi": 41})
    assert rec({"channel_z": -1.3, "rsi": 25}).startswith(ps.REC_WAIT)
    assert rec({"channel_z": 0.4, "rsi": 55}).startswith(ps.REC_ABOVE)
    cheap = qh.QualityRule(max_pe_vs_median=1.0, max_peg=2.0)
    row = {"channel_z": -1.5, "rsi": 45, "pe_vs_median": 1.3, "peg": 1.5}
    assert rec(row, cheap) == f"{ps.REC_EXPENSIVE} (P/E vs 5y median)"
    assert rec({**row, "pe_vs_median": 0.9}, cheap).startswith(ps.REC_BUY)
    assert rec({**row, "pe_vs_median": 0.9, "peg": np.nan}, cheap).startswith(ps.REC_NO_DATA)
    order = [ps.recommendation_rank(x) for x in (ps.REC_BUY, ps.REC_WAIT, ps.REC_EXPENSIVE)]
    assert order == sorted(order)


def test_default_strategy_reads_the_configured_filters():
    from src.analytics import picking_strategy as ps
    from src.analytics import stock_picking as sp

    cfg = sp.load_config()
    d = ps.StrategySettings.default(cfg)
    for key in ps.FILTER_KEYS:
        assert getattr(d.rule, key) == cfg.default_strategy.get(key)
    assert d.max_weight_pct == round(cfg.max_position_weight * 100, 1)


def test_candidates_today_rank_after_valuation_filters():
    from src.analytics import picking_strategy as ps
    from src.analytics import stock_picking as sp

    hist = {
        t: qh.history_frame(
            [(pd.Timestamp("2026-03-01"), pd.Timestamp("2025-12-31"), {"quality_score": q})], "x"
        )
        for t, q in (("A", 90.0), ("B", 80.0), ("C", 70.0))
    }
    plan = ps.QualityPlan(histories=hist, names={}, source="x", static_members=list(hist))
    settings = ps.replace(
        ps.StrategySettings.default(sp.load_config()),
        rule=qh.QualityRule(top_n=2, max_pe_vs_median=1.0),
    )
    valuation = pd.DataFrame({"pe_vs_median": [1.4, 0.9, 0.7]}, index=["A", "B", "C"])
    day = pd.Timestamp("2026-06-01")
    top = ps.candidates_today(plan, settings, day, valuation)
    assert sorted(top.index[top["candidate"]]) == ["B", "C"]  # A too expensive, C moves up
    assert not ps.candidates_today(plan, settings, day)["candidate"].any()  # no valuation

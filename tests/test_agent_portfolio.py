"""Portfolio Tracker agent: proposals are validated, never written until approved."""

from __future__ import annotations

import json
from datetime import date

import pytest

from src.agent.portfolio_tools import DUPLICATE_WARNING, PortfolioToolbox
from src.agent.prompts import portfolio_context_prompt, portfolio_tool_prompt
from src.portfolio.db import PortfolioDB

TODAY = date(2026, 12, 28)


@pytest.fixture
def db(tmp_path):
    d = PortfolioDB(tmp_path / "pf.db")
    d.seed_defaults()
    d.get_or_create_account("CTO · Broker A", "CTO")
    d.get_or_create_account("PEA · Broker B", "PEA")
    return d


@pytest.fixture
def box(db):
    return PortfolioToolbox(db, today=TODAY)


def _call(box: PortfolioToolbox, name: str, **args) -> dict:
    return json.loads(box.execute(name, args))


def _buy(**over) -> dict:
    row = {
        "date": "2026-12-20",
        "kind": "Buy",
        "account": "Broker A",  # partial account name
        "instrument": "IE00B4L5Y983",  # ISIN of an existing instrument
        "amount_eur": 1001.5,
        "quantity": 7.9,
        "comment": "fees 1.50",
    }
    return {**row, **over}


def test_reference_has_names_but_no_amounts(box):
    ref = _call(box, "get_portfolio_reference")
    assert ref["today"] == "2026-12-28"
    assert {"CTO · Broker A", "PEA · Broker B"} <= {a["name"] for a in ref["accounts"]}
    assert any(i["ticker"] == "EUNL.DE" for i in ref["instruments"])
    assert "Buy" in ref["transaction_types"]
    text = json.dumps(ref)
    assert "amount" not in text.replace("amount =", "")  # rules mention amounts, data doesn't


def test_proposal_is_not_written_until_applied(box, db):
    before = len(db.transactions())
    result = _call(box, "propose_transactions", transactions=[_buy()])
    assert result["status"] == "awaiting_user_approval" and result["added"] == 0
    assert len(db.transactions()) == before  # nothing written by the tool
    row = box.proposal.rows[0]
    assert (row.account, row.sleeve, row.kind) == ("CTO · Broker A", "FTSE Global All Cap", "Buy")
    box.proposal.apply(db)
    tx = db.transactions()
    assert len(tx) == before + 1
    assert tx.iloc[-1]["source"] == "agent" and tx.iloc[-1]["amount"] == 1001.5


def test_errors_reject_the_whole_proposal(box):
    bad = [
        _buy(),
        _buy(kind="Purchase"),
        _buy(date="2027-01-05"),
        _buy(account="Unknown bank"),
        _buy(quantity=None),  # a Buy of an instrument needs a quantity
        _buy(amount_eur="abc"),
    ]
    result = _call(box, "propose_transactions", transactions=bad)
    assert result["status"] == "rejected"
    assert len(result["errors"]) == 5
    assert box.proposal is None
    joined = " ".join(result["errors"])
    for needle in ("Unknown type", "future", "Unknown account", "quantity", "not a number"):
        assert needle in joined


def test_instrument_matching_and_sleeve_checks(box):
    ok = _call(
        box,
        "propose_transactions",
        transactions=[
            _buy(instrument="EUNL.DE"),  # by ticker
            _buy(instrument="iShares Core MSCI World"),  # by name
            {"date": "2026-12-01", "kind": "Interest", "account": "Broker B",
             "sleeve": "Cash (Euro fund)", "amount_eur": 12.3},  # sleeve-level flow
        ],
    )  # fmt: skip
    assert ok["status"] == "awaiting_user_approval"
    assert box.proposal.rows[2].instrument_id is None
    wrong = _call(box, "propose_transactions", transactions=[_buy(sleeve="Gold")])
    assert "belongs to the FTSE Global All Cap sleeve" in wrong["errors"][0]


def test_new_instrument_created_only_on_approval(box, db):
    rows = [
        _buy(instrument="Hermès", isin="FR0000052292", ticker="RMS.PA", sleeve="Stock Picking"),
        _buy(instrument="Hermès", isin="FR0000052292", sleeve="Stock Picking", amount_eur=10.0),
    ]
    result = _call(box, "propose_transactions", transactions=rows)
    assert result["status"] == "awaiting_user_approval"
    assert len(box.proposal.new_instruments) == 1  # both rows share the new instrument
    assert "new instrument" in box.proposal.rows[0].warnings
    assert "RMS.PA" not in set(db.instruments()["ticker"])
    box.proposal.apply(db)
    inst = db.instruments().set_index("ticker")
    assert inst.loc["RMS.PA", "sleeve"] == "Stock Picking"
    assert (db.transactions()["instrument_id"] == inst.loc["RMS.PA", "id"]).sum() == 2
    missing = _call(box, "propose_transactions", transactions=[_buy(instrument="Unknown Co")])
    assert "give its sleeve" in missing["errors"][0]
    bad_isin = _call(
        box,
        "propose_transactions",
        transactions=[_buy(instrument="X", isin="FR123", sleeve="Stock Picking")],
    )
    assert "not a valid ISIN" in bad_isin["errors"][0]


def test_duplicate_is_flagged(box, db):
    _call(box, "propose_transactions", transactions=[_buy()])
    box.proposal.apply(db)
    again = _call(box, "propose_transactions", transactions=[_buy()])
    assert again["status"] == "awaiting_user_approval"
    assert DUPLICATE_WARNING in again["rows"][0]["warnings"]


def test_tolerant_arguments_and_unknown_tool(box):
    as_text = box.execute("propose_transactions", {"transactions": json.dumps([_buy()])})
    assert json.loads(as_text)["status"] == "awaiting_user_approval"
    single = box.execute("propose_transactions", {"transactions": _buy(amount_eur="1 001,50")})
    assert json.loads(single)["rows"][0]["amount_eur"] == 1001.5
    assert "error" in json.loads(box.execute("nope", {}))
    assert "error" in json.loads(box.execute("propose_transactions", {"transactions": []}))


def test_prompts_forbid_writing_without_approval(box):
    tool = portfolio_tool_prompt()
    assert "NEVER write" in tool and "propose_transactions" in tool
    context = portfolio_context_prompt("Accounts: x")
    assert "cannot prepare transactions" in context and "Accounts: x" in context
    names = {t["function"]["name"] for t in box.ollama_tools()}
    assert names == {"get_portfolio_reference", "propose_transactions"}


# ---------------------------------------------------------------- shared figures


def _figures_db(db):
    from src.portfolio.db import Transaction

    ids = dict(zip(db.sleeves()["name"], db.sleeves()["id"], strict=True))
    inst = db.instruments().set_index("ticker")["id"]
    acc = dict(zip(db.accounts()["name"], db.accounts()["id"], strict=True))
    world, gold = int(inst["EUNL.DE"]), int(inst["GOLD.PA"])
    db.add_transactions(
        [
            Transaction(date(2026, 1, 5), acc["CTO · Broker A"], ids["FTSE Global All Cap"],
                        "Buy", 1000.0, world, 10.0),
            Transaction(date(2026, 1, 5), acc["PEA · Broker B"], ids["Gold"], "Buy", 500.0,
                        gold, 5.0),
        ]
    )  # fmt: skip
    return {world: 120.0, gold: 90.0}


def _figures(db, prices):
    import pandas as pd

    from src.agent.portfolio_tools import PortfolioFigures
    from src.portfolio.snapshot import build_snapshot

    def fixed(instruments):
        return pd.DataFrame(
            {"id": list(prices), "price": list(prices.values()), "price_date": [TODAY] * 2}
        )

    return PortfolioFigures(db, load=lambda d: build_snapshot(d, TODAY, fixed))


def test_figure_tools_only_when_shared(box, db):
    names = {t["function"]["name"] for t in box.ollama_tools()}
    assert "get_portfolio_overview" not in names
    refused = json.loads(box.execute("get_positions", {}))
    assert "not shared" in refused["error"]
    shared = PortfolioToolbox(db, today=TODAY, figures=_figures(db, _figures_db(db)))
    names = {t["function"]["name"] for t in shared.ollama_tools()}
    assert {"get_portfolio_overview", "get_positions", "get_sleeve_performance"} <= names


def test_overview_positions_and_performance(db):
    prices = _figures_db(db)
    box = PortfolioToolbox(db, today=TODAY, figures=_figures(db, prices))
    ov = json.loads(box.execute("get_portfolio_overview", {}))
    assert ov["invested_portfolio_eur"] == 10 * 120.0 + 5 * 90.0
    assert ov["net_invested_eur"] == 1500.0 and ov["gain_eur"] == 150.0
    alloc = {a["sleeve"]: a for a in ov["allocation"]}
    world = alloc["FTSE Global All Cap"]
    assert world["value_eur"] == 1200.0 and world["target"] == 0.5
    assert world["gap_eur"] == pytest.approx(1200.0 - 0.5 * 1650.0)
    assert sum(a["next_dca_dynamic_eur"] for a in ov["allocation"]) == pytest.approx(
        ov["monthly_dca_eur"]
    )
    assert ov["value_by_envelope_eur"] == {"CTO": 1200.0, "PEA": 450.0}
    lines = json.loads(box.execute("get_positions", {"account": "broker b"}))
    assert len(lines) == 1 and lines[0]["envelope"] == "PEA"
    assert lines[0]["avg_cost_eur"] == 100.0 and lines[0]["unrealised_gain_eur"] == -50.0
    perf = {p["sleeve"]: p for p in json.loads(box.execute("get_sleeve_performance", {}))}
    assert perf["Gold"]["gain_eur"] == -50.0 and perf["Gold"]["status"] == "held"
    assert "31.4%" in portfolio_tool_prompt(figures=True)
    assert "Share my figures" in portfolio_tool_prompt(figures=False)


def test_shared_isin_needs_the_sleeve(box):
    # The defaults hold the gold ETC twice: Gold sleeve (GOLD.PA) and Enhanced Brown (GLDA.DE).
    gold = _buy(instrument="FR0013416716", amount_eur=500.0, quantity=3.0)
    result = _call(box, "propose_transactions", transactions=[gold])
    assert result["status"] != "awaiting_user_approval"
    assert "several sleeves" in json.dumps(result)
    for sleeve, name in [("Gold", "Amundi Physical Gold"), ("Enhanced Brown", "(Brown)")]:
        result = _call(box, "propose_transactions", transactions=[{**gold, "sleeve": sleeve}])
        assert result["status"] == "awaiting_user_approval"
        assert name in box.proposal.rows[0].instrument
    # A name shared by two sleeves ("Euro fund") resolves within the given sleeve.
    fund = _buy(instrument="Euro fund", amount_eur=100.0, quantity=None, sleeve="Enhanced Brown")
    result = _call(box, "propose_transactions", transactions=[fund])
    assert result["status"] == "awaiting_user_approval"
    assert box.proposal.rows[0].instrument == "Euro fund (Brown)"

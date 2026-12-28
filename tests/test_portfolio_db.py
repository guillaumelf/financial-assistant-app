"""Portfolio Tracker: local database, defaults and spreadsheet import (synthetic workbooks)."""

from __future__ import annotations

from datetime import date, datetime

import openpyxl
import pandas as pd
import pytest

from src.portfolio.db import (
    PortfolioDataError,
    PortfolioDB,
    Transaction,
    check_weights,
    load_defaults,
)
from src.portfolio.importer import (
    UNASSIGNED_ACCOUNT,
    account_name,
    import_stock_dashboard,
    import_tracker,
    sleeve_for,
    ticker_candidates,
)


@pytest.fixture
def db(tmp_path):
    d = PortfolioDB(tmp_path / "pf.db")
    d.seed_defaults()
    return d


def _ids(db: PortfolioDB) -> dict[str, int]:
    s = db.sleeves()
    return dict(zip(s["name"], s["id"], strict=True))


# ---------------------------------------------------------------- defaults & weights
def test_shipped_defaults_are_valid():
    raw = load_defaults()
    total = check_weights(s["target"] for s in raw["sleeves"])
    assert total == pytest.approx(1.0)
    sleeves = {s["name"] for s in raw["sleeves"]}
    tickers = [i["ticker"] for i in raw["instruments"] if i.get("ticker")]
    assert len(tickers) == len(set(tickers))
    assert all(i["sleeve"] in sleeves for i in raw["instruments"])
    assert all(s["active"] in tickers for s in raw["sleeves"] if s.get("active"))
    legacy = {k: v for k, v in raw["legacy_labels"].items() if not k.startswith("_")}
    assert set(legacy.values()) <= sleeves


def test_seed_is_idempotent_and_sets_active_instrument(db):
    db.seed_defaults()
    s = db.sleeves().set_index("name")
    assert len(s) == len(load_defaults()["sleeves"])
    assert s.loc["FTSE Global All Cap", "active_instrument"] == "Vanguard FTSE Global All Cap"
    assert s.loc["Savings accounts", "in_portfolio"] == 0
    assert db.monthly_dca() == 0.0


@pytest.mark.parametrize(
    "weights", [[0.6, 0.5], [1.2], [-0.1, 0.5], [float("nan")]], ids=["sum", "one", "neg", "nan"]
)
def test_weights_guard(weights):
    with pytest.raises(PortfolioDataError):
        check_weights(weights)


def test_weights_may_stay_below_100(db):
    assert check_weights([0.5, 0.3]) == pytest.approx(0.8)
    edited = db.sleeves()
    edited.loc[edited["name"] == "FTSE Global All Cap", "target"] = 0.9
    with pytest.raises(PortfolioDataError, match="exceed 100%"):
        db.save_sleeves(edited)
    assert db.sleeves().set_index("name").loc["FTSE Global All Cap", "target"] == 0.5


def test_save_sleeves_add_rename_delete(db):
    edited = db.sleeves()
    edited.loc[edited["name"] == "Short Term Bonds", "name"] = "Bonds"
    edited = edited[edited["name"] != "Momentum"]  # has an instrument -> cannot be deleted
    with pytest.raises(PortfolioDataError, match="cannot be deleted"):
        db.save_sleeves(edited)
    edited = db.sleeves()
    edited.loc[edited["name"] == "Short Term Bonds", "name"] = "Bonds"
    new = {"id": None, "name": "Private equity", "target": 0.0, "risk": "Offensive"}
    db.save_sleeves(pd.concat([edited, pd.DataFrame([new])], ignore_index=True))
    names = list(db.sleeves()["name"])
    assert "Bonds" in names and "Private equity" in names and "Short Term Bonds" not in names


def test_save_instruments_moves_and_keeps_active_consistent(db):
    ids = _ids(db)
    edited = db.instruments()
    edited.loc[edited["ticker"] == "IS3R.DE", "sleeve"] = "FTSE Global All Cap"
    db.save_instruments(edited, ids)
    s = db.sleeves().set_index("name")
    assert pd.isna(s.loc["Momentum", "active_instrument_id"])  # moved out of its sleeve
    dup = db.instruments()
    dup.loc[dup["ticker"] == "MSTR", "ticker"] = "VGLA.DE"
    with pytest.raises(PortfolioDataError, match="same ticker"):
        db.save_instruments(dup, ids)


def test_active_instrument_must_belong_to_sleeve(db):
    ids = _ids(db)
    mstr = int(db.instruments().set_index("ticker").loc["MSTR", "id"])
    with pytest.raises(PortfolioDataError):
        db.set_active_instrument(ids["Gold"], mstr)
    db.set_active_instrument(ids["$MSTR"], None)
    assert pd.isna(db.sleeves().set_index("name").loc["$MSTR", "active_instrument_id"])


def test_budget_gives_monthly_dca(db):
    db.save_budget(
        pd.DataFrame(
            [
                {"label": "Salary", "kind": "Income", "amount": 3000.0},
                {"label": "Rent", "kind": "Expense", "amount": 900.0},
                {"label": "Fun", "kind": "Expense", "amount": 300.0},
            ]
        )
    )
    assert db.monthly_dca() == pytest.approx(1800.0)
    with pytest.raises(PortfolioDataError):
        db.save_budget(pd.DataFrame([{"label": "x", "kind": "Income", "amount": -1.0}]))


# ---------------------------------------------------------------- transactions
def test_transaction_rules(db):
    ids = _ids(db)
    acc = db.get_or_create_account("PEA · Broker", "PEA", "Broker")
    assert db.get_or_create_account("PEA · Broker", "PEA", "Broker") == acc
    vgla = int(db.instruments().set_index("ticker").loc["VGLA.DE", "id"])
    base = {"date": date(2026, 1, 2), "account_id": acc, "sleeve_id": ids["FTSE Global All Cap"]}
    tid = db.add_transaction(
        Transaction(**base, kind="Buy", amount=500.0, instrument_id=vgla, quantity=100)
    )
    db.add_transaction(Transaction(**base, kind="Buy", amount=300.0))  # sleeve-level flow
    bad = [
        Transaction(**base, kind="Buy", amount=-1.0),
        Transaction(**base, kind="Gift", amount=1.0),
        Transaction(**base, kind="Buy", amount=1.0, instrument_id=vgla),  # no quantity
        Transaction(**base, kind="Opening", amount=1.0, quantity=1.0),  # no instrument
    ]
    for tx in bad:
        with pytest.raises(PortfolioDataError):
            db.add_transaction(tx)
    other = {**base, "sleeve_id": ids["Gold"]}
    with pytest.raises(PortfolioDataError, match="another sleeve"):
        db.add_transaction(
            Transaction(**other, kind="Buy", amount=1.0, instrument_id=vgla, quantity=1)
        )
    with pytest.raises(PortfolioDataError):
        db.get_or_create_account("X", "Wallet")
    tx = db.transactions()
    assert len(tx) == 2 and tx["date"].iloc[0] == date(2026, 1, 2)
    assert db.delete_transactions([tid]) == 1
    assert len(db.transactions()) == 1


def test_valuation_upsert(db):
    acc = db.get_or_create_account("AV · Insurer", "AV", "Insurer")
    scpi = int(db.instruments().set_index("ticker").loc["SCPI", "id"])
    db.set_valuation(date(2026, 12, 1), acc, scpi, 8000.0)
    db.set_valuation(date(2026, 12, 1), acc, scpi, 8100.0)
    v = db.valuations()
    assert len(v) == 1 and v["value"].iloc[0] == 8100.0
    with pytest.raises(PortfolioDataError):
        db.set_valuation(date(2026, 12, 1), acc, scpi, -1.0)


# ---------------------------------------------------------------- import
def _tracker_xlsx(path):
    wb = openpyxl.Workbook()
    params = wb.active
    params.title = " ⚙ Paramètres"
    params.append(["Actif", "Code ISIN", "Libellé", "Type de flux", "Montant"])
    params.append(["MSCI World", "X", "Salaire mensuel\nnet", "Entrée", 3000])
    params.append([None, None, "Dépenses courantes", "Sortie", 1000])
    params.append([None, None, "Investissement", "Epargne", 2000])
    hist = wb.create_sheet(" 📖 Historique transactions")
    hist.append(
        [
            "Actif",
            "Type d'actif",
            "Type d'enveloppe",
            "Nom courtier",
            "Type d'allocation stratégique",
            "Type de transaction",
            "Montant",
            "Quantité",
            "Date",
            "Commentaire",
        ]
    )
    d = datetime(2026, 3, 2)
    hist.append(["MSCI World", "Actions", "PEA", "Broker", "Off", "Achat", 1000.0, 10, d, "DCA"])
    hist.append(["MSCI World", "Actions", "PEA", "Broker", "Off", "Vente", -400.0, -4, d, None])
    hist.append(["Short Term Bonds", "Fonds", "AV", "Insurer", "Def", "Achat", 500.0, 0, d, ""])
    hist.append(["Short Term Bonds", "ETF", "CTO", "Broker", "Def", "Achat", 50.0, 1, d, ""])
    hist.append(["Cash", "Livret LDDS", "Livret d'épargne", "Bank", "P", "Dépôt", 300, 1, d, ""])
    hist.append(["Mystery", "Actions", "PEA", "Broker", "Off", "Achat", 1.0, 1, d, ""])
    hist.append(["SCPI", "SCPI", "AV", "Insurer", "Def", "Cadeau", 1.0, 1, d, ""])
    hist.append([None] * 10)
    wb.save(path)


def test_import_tracker(db, tmp_path):
    path = tmp_path / "tracker.xlsx"
    _tracker_xlsx(path)
    report = import_tracker(db, path)
    assert report.transactions == 5 and len(report.skipped) == 2
    assert report.accounts == {
        "PEA · Broker",
        "AV · Insurer",
        "CTO · Broker",
        "Livret LDDS · Bank",
    }
    tx = db.transactions()
    assert (tx["amount"] >= 0).all() and set(tx["source"]) == {"import"}
    assert tx["instrument_id"].isna().all()
    by_sleeve = tx.groupby("sleeve")["amount"].sum()
    assert by_sleeve["FTSE Global All Cap"] == 1400.0
    assert by_sleeve["Cash (Euro fund)"] == 500.0  # AV short term bonds = euro fund
    assert by_sleeve["Short Term Bonds"] == 50.0
    assert by_sleeve["Savings accounts"] == 300.0
    assert db.monthly_dca() == pytest.approx(2000.0)
    assert list(db.budget()["label"]) == ["Salaire mensuel net", "Dépenses courantes"]
    assert db.delete_imported() == 5


def test_label_and_account_helpers():
    legacy = {"Short Term Bonds|AV": "Euro fund", "Short Term Bonds": "Bonds"}
    assert sleeve_for("Short Term Bonds", "AV", legacy) == "Euro fund"
    assert sleeve_for("Short Term Bonds", "CTO", legacy) == "Bonds"
    assert sleeve_for("Other", "CTO", legacy) is None
    assert account_name("Savings", "Bank", "Livret A") == "Livret A · Bank"
    assert account_name("PEA", "Broker", "Actions") == "PEA · Broker"
    assert ticker_candidates("ASML", "Euronext AMS") == ["ASML.AS", "ASML"]
    assert ticker_candidates("MSFT", "Nasdaq (USA)") == ["MSFT"]


def test_import_stock_dashboard(db, tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Stocks report 📊"
    ws.append(["Entreprise", "Ticker", "Code ISIN", "Place Boursière", "Prix Actuel (€)",
               "Nombre de parts", "PRU (€)"])  # fmt: skip
    ws.append(["Microsoft", "MSFT", "US5949181045", "Nasdaq (USA)", 431.0, 2.0, 300.0])
    ws.append(["ASML", "ASML", "NL0010273215", "Euronext AMS", 1281.0, 1.0, 1286.6])
    ws.append(["Mastercard", "MA", "US58733R1023", "Nasdaq (USA)", 612.0, None, None])
    ws.append(["Ghost", "ZZZZ", "", "Nasdaq (USA)", 1.0, 1.0, 1.0])
    path = tmp_path / "stocks.xlsx"
    wb.save(path)
    known = {"MSFT", "ASML.AS", "MA"}
    report = import_stock_dashboard(
        db, path, lambda c: next((t for t in c if t in known), None), as_of=date(2026, 12, 28)
    )
    assert report.instruments == 2 and report.openings == 2 and len(report.skipped) == 1
    assert "MA" not in set(db.instruments()["ticker"])  # sold line left out
    inst = db.instruments().set_index("ticker")
    assert inst.loc["ASML.AS", "sleeve"] == "Stock Picking"
    tx = db.transactions()
    assert set(tx["kind"]) == {"Opening"} and set(tx["account"]) == {UNASSIGNED_ACCOUNT}
    assert tx.set_index("ticker").loc["MSFT", "amount"] == pytest.approx(600.0)


def test_save_accounts_rename_add_and_guard(db):
    ids = _ids(db)
    acc = db.get_or_create_account("CTO · Old", "CTO", "Old")
    db.add_transaction(Transaction(date(2026, 1, 2), acc, ids["Gold"], "Buy", 100.0, comment="x"))
    edited = db.accounts()
    edited.loc[edited["id"] == acc, "broker"] = "Kept"
    new = {"id": None, "name": "CTO · New", "envelope": "CTO", "broker": "New"}
    db.save_accounts(pd.concat([edited, pd.DataFrame([new])], ignore_index=True))
    a = db.accounts().set_index("name")
    assert a.loc["CTO · Old", "broker"] == "Kept" and "CTO · New" in a.index
    with pytest.raises(PortfolioDataError, match="cannot be deleted"):
        db.save_accounts(db.accounts()[db.accounts()["id"] != acc])
    bad = db.accounts()
    bad.loc[:, "envelope"] = "Wallet"
    with pytest.raises(PortfolioDataError, match="envelope"):
        db.save_accounts(bad)


def test_update_transactions_moves_account_and_validates(db):
    ids = _ids(db)
    old = db.get_or_create_account("To assign", "Other")
    new = db.get_or_create_account("CTO · New", "CTO", "New")
    msft = db.add_instrument("Microsoft", ids["Stock Picking"], ticker="MSFT")
    db.add_transaction(
        Transaction(date(2026, 12, 28), old, ids["Stock Picking"], "Opening", 600.0, msft, 2.0)
    )
    db.add_transaction(Transaction(date(2026, 12, 1), old, ids["Gold"], "Buy", 50.0))
    edited = db.transactions()
    edited.loc[edited["kind"] == "Opening", "account_id"] = new
    assert db.update_transactions(edited) == 1  # unchanged row not rewritten
    tx = db.transactions().set_index("kind")
    assert tx.loc["Opening", "account"] == "CTO · New"
    assert tx.loc["Opening", "instrument"] == "Microsoft"  # sleeve/instrument kept
    broken = db.transactions()
    broken.loc[broken["kind"] == "Opening", "quantity"] = None
    with pytest.raises(PortfolioDataError):
        db.update_transactions(broken)
    assert db.transactions().set_index("kind").loc["Opening", "quantity"] == 2.0

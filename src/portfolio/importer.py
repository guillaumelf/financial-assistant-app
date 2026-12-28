"""One-off import of the former spreadsheets (exported as .xlsx) into the local database.

* Portfolio tracker: the transaction log becomes sleeve-level cash flows (the old labels map to
  sleeves through ``legacy_labels``; quantities are not imported because one label often covered
  several successive instruments), and the budget table fills the budget.
* Stock picking dashboard: each held stock becomes an instrument of the "Stock Picking" sleeve
  with an opening position (shares, average cost) in a placeholder account, to be moved to the
  right account in the transaction log; lines without shares (sold) are left out.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, BinaryIO

import openpyxl
import pandas as pd

from src.portfolio.db import PortfolioDataError, PortfolioDB, Transaction, load_defaults

logger = logging.getLogger(__name__)

KIND_MAP = {
    "achat": "Buy",
    "vente": "Sell",
    "dividende": "Dividend",
    "intérêts": "Interest",
    "frais": "Fee",
    "dépôt": "Deposit",
    "retrait": "Withdrawal",
}
ENVELOPE_MAP = {
    "pea": "PEA",
    "cto": "CTO",
    "av": "AV",
    "livret d'épargne": "Savings",
    "compte courant": "Current",
}
BUDGET_MAP = {"entrée": "Income", "sortie": "Expense"}
EXCHANGE_SUFFIX = {
    "euronext par": ".PA",
    "euronext ams": ".AS",
    "euronext bru": ".BR",
    "euronext mil": ".MI",
    "xetra": ".DE",
}
STOCK_SLEEVE = "Stock Picking"
UNASSIGNED_ACCOUNT = "Stock picking · to assign"

TickerResolver = Callable[[list[str]], str | None]


@dataclass
class ImportReport:
    transactions: int = 0
    budget_lines: int = 0
    instruments: int = 0
    openings: int = 0
    accounts: set[str] = field(default_factory=set)
    skipped: list[str] = field(default_factory=list)


def _sheet(wb: openpyxl.Workbook, needle: str) -> Any:
    for name in wb.sheetnames:
        if needle.lower() in name.lower():
            return wb[name]
    raise PortfolioDataError(f"No sheet containing {needle!r} in the workbook")


def _rows(ws: Any) -> Iterable[dict[str, Any]]:
    """Rows as dicts keyed by the stripped header of the first row."""
    it = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(it)]
    for values in it:
        yield {h: v for h, v in zip(header, values, strict=False) if h}


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise PortfolioDataError(f"Not a date: {value!r}")


def sleeve_for(label: str, envelope: str, legacy: Mapping[str, str]) -> str | None:
    """Sleeve of an old spreadsheet label (``label|envelope`` wins over ``label``)."""
    return legacy.get(f"{label}|{envelope}") or legacy.get(label)


def account_name(envelope: str, broker: str, asset_type: str) -> str:
    # Savings accounts are told apart by their type (Livret A, LDDS...), not their bank.
    label = asset_type if envelope == "Savings" and asset_type else envelope
    return f"{label} · {broker}" if broker else label


def import_tracker(
    db: PortfolioDB, source: Path | BinaryIO, defaults: Mapping | None = None
) -> ImportReport:
    """Import the transaction log and the budget of the portfolio tracker workbook."""
    raw = defaults if defaults is not None else load_defaults()
    legacy = {k: v for k, v in raw["legacy_labels"].items() if not k.startswith("_")}
    sleeves = dict(zip(db.sleeves()["name"], db.sleeves()["id"], strict=True))
    wb = openpyxl.load_workbook(source, data_only=True, read_only=True)
    report = ImportReport()
    accounts: dict[str, int] = {}

    for n, row in enumerate(_rows(_sheet(wb, "Historique")), start=2):
        label = _text(row.get("Actif"))
        if not label:
            continue
        kind = KIND_MAP.get(_text(row.get("Type de transaction")).lower())
        envelope = ENVELOPE_MAP.get(_text(row.get("Type d'enveloppe")).lower())
        sleeve = sleeve_for(label, envelope or "", legacy)
        problem = (
            "unknown transaction type"
            if kind is None
            else "unknown envelope"
            if envelope is None
            else f"no sleeve for label {label!r}"
            if sleeve is None or sleeve not in sleeves
            else None
        )
        try:
            day = _day(row.get("Date"))
            amount = abs(float(row.get("Montant") or 0.0))
        except (PortfolioDataError, TypeError, ValueError) as exc:
            problem = problem or str(exc)
        if problem:
            report.skipped.append(f"Row {n}: {problem}")
            continue
        broker = _text(row.get("Nom courtier"))
        name = account_name(envelope, broker, _text(row.get("Type d'actif")))
        if name not in accounts:
            accounts[name] = db.get_or_create_account(name, envelope, broker)
        db.add_transaction(
            Transaction(
                date=day,
                account_id=accounts[name],
                sleeve_id=int(sleeves[sleeve]),
                kind=kind,
                amount=amount,
                comment=_text(row.get("Commentaire")),
                source="import",
            )
        )
        report.transactions += 1
    report.accounts = set(accounts)

    budget = []
    for row in _rows(_sheet(wb, "Paramètres")):
        kind = BUDGET_MAP.get(_text(row.get("Type de flux")).lower())
        label = _text(row.get("Libellé")).replace("\n", " ")
        if kind and label:
            budget.append({"label": label, "kind": kind, "amount": float(row.get("Montant") or 0)})
    if budget:
        db.save_budget(pd.DataFrame(budget))
        report.budget_lines = len(budget)
    wb.close()
    return report


def ticker_candidates(ticker: str, exchange: str) -> list[str]:
    """Yahoo symbols to try for a stock: exchange suffix first, then the plain ticker."""
    suffix = EXCHANGE_SUFFIX.get(exchange.lower().strip(), "")
    return [*dict.fromkeys([f"{ticker}{suffix}", ticker])]


def import_stock_dashboard(
    db: PortfolioDB,
    source: Path | BinaryIO,
    resolve: TickerResolver,
    as_of: date | None = None,
) -> ImportReport:
    """Create the stock instruments and the opening positions of the stock picking dashboard."""
    sleeves = dict(zip(db.sleeves()["name"], db.sleeves()["id"], strict=True))
    if STOCK_SLEEVE not in sleeves:
        raise PortfolioDataError(f"The {STOCK_SLEEVE!r} sleeve is missing")
    sleeve_id = int(sleeves[STOCK_SLEEVE])
    wb = openpyxl.load_workbook(source, data_only=True, read_only=True)
    report = ImportReport()
    as_of = as_of or date.today()
    account_id: int | None = None

    for n, row in enumerate(_rows(_sheet(wb, "Stocks report")), start=2):
        ticker = _text(row.get("Ticker")).upper()
        if not ticker:
            continue
        shares, cost = row.get("Nombre de parts"), row.get("PRU (€)")
        if not shares or not cost:
            continue  # not held any more (sold): no instrument
        exchange = _text(row.get("Place Boursière"))
        symbol = resolve(ticker_candidates(ticker, exchange))
        if symbol is None:
            report.skipped.append(f"Row {n}: no Yahoo quote for {ticker}")
            continue
        instrument_id = db.add_instrument(
            name=_text(row.get("Entreprise")) or ticker,
            sleeve_id=sleeve_id,
            ticker=symbol,
            isin=_text(row.get("Code ISIN")) or None,
            exchange=exchange,
        )
        report.instruments += 1
        if account_id is None:
            account_id = db.get_or_create_account(UNASSIGNED_ACCOUNT, "Other")
            report.accounts.add(UNASSIGNED_ACCOUNT)
        db.add_transaction(
            Transaction(
                date=as_of,
                account_id=account_id,
                sleeve_id=sleeve_id,
                instrument_id=instrument_id,
                kind="Opening",
                amount=float(shares) * float(cost),
                quantity=float(shares),
                comment="Imported from the stock picking dashboard",
                source="import",
            )
        )
        report.openings += 1
    wb.close()
    return report

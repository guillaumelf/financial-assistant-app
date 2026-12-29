"""Portfolio Tracker agent: reference data, *proposed* transactions and, when the user
shares them, the portfolio's figures.

The agent never writes to the database. ``propose_transactions`` validates the rows and keeps
them as a :class:`Proposal`; only the user's click on the approval card (``src/ui/portfolio/
agent.py``) adds them. Without the sidebar's "share my figures" switch the tools expose names
only (sleeves, accounts, instruments); with it, :class:`PortfolioFigures` adds the allocation,
positions and performance so the agent can suggest arbitrages — still without trading.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import pandas as pd

from src.data.justetf_client import is_isin
from src.portfolio import analytics as an
from src.portfolio.db import KINDS, PortfolioDataError, PortfolioDB, Transaction
from src.portfolio.snapshot import Snapshot, build_snapshot

logger = logging.getLogger(__name__)

KIND_RULES = {
    "Buy": "purchase: amount = total euros paid INCLUDING fees; quantity = units bought "
    "(none for a manually valued line: euro fund, SCPI, Enhanced Brown global line)",
    "Sell": "sale: amount = net euros received AFTER fees; quantity = units sold. Arbitrage "
    "(the sale funds a purchase in the same account): amount = gross euros, its fees added "
    "to the purchase",
    "Dividend": "income paid out in cash (stock dividend, SCPI rent); no quantity",
    "Interest": "income credited to the line itself (euro fund, savings account)",
    "Fee": "fee taken from a position (quantity only if paid in units, e.g. SCPI shares)",
    "Deposit": "money put on a savings / current account",
    "Withdrawal": "money taken from a savings / current account",
    "Opening": "position held before the log started (quantity + total cost); rarely needed",
}
DUPLICATE_TOLERANCE_EUR = 0.01
DUPLICATE_WARNING = "possible duplicate: same day, account, type and amount already logged"


@dataclass(frozen=True)
class ProposedRow:
    date: date
    kind: str
    account_id: int
    account: str
    sleeve_id: int
    sleeve: str
    instrument_id: int | None  # negative = new instrument (index -id - 1)
    instrument: str
    amount: float
    quantity: float | None
    comment: str
    warnings: tuple[str, ...] = ()

    def transaction(self) -> Transaction:
        return Transaction(
            date=self.date,
            account_id=self.account_id,
            sleeve_id=self.sleeve_id,
            kind=self.kind,
            amount=self.amount,
            instrument_id=self.instrument_id,
            quantity=self.quantity,
            comment=self.comment,
            source="agent",
        )


@dataclass
class Proposal:
    rows: list[ProposedRow]
    new_instruments: list[dict[str, Any]] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": r.date,
                    "type": r.kind,
                    "instrument": r.instrument,
                    "quantity": r.quantity,
                    "amount": r.amount,
                    "account": r.account,
                    "sleeve": r.sleeve,
                    "comment": r.comment,
                    "warnings": " · ".join(r.warnings),
                }
                for r in self.rows
            ]
        )

    def apply(self, db: PortfolioDB) -> list[int]:
        return db.add_transactions([r.transaction() for r in self.rows], self.new_instruments)


class ProposalError(ValueError):
    pass


def _match(value: str, options: dict[str, Any], what: str) -> Any:
    """Exact (case-insensitive) name, else a unique partial match."""
    key = value.strip().casefold()
    exact = [v for name, v in options.items() if name.casefold() == key]
    if exact:
        return exact[0]
    partial = {name: v for name, v in options.items() if key and key in name.casefold()}
    if len(partial) == 1:
        return next(iter(partial.values()))
    hint = f"ambiguous: {', '.join(partial)}" if partial else f"known: {', '.join(options)}"
    raise ProposalError(f"Unknown {what} {value!r} ({hint})")


def _number(value: Any, what: str, required: bool = True) -> float | None:
    if value is None or value == "":
        if required:
            raise ProposalError(f"Missing {what}")
        return None
    try:
        number = float(str(value).replace(",", ".").replace(" ", ""))
    except ValueError:
        raise ProposalError(f"{what} {value!r} is not a number") from None
    if not math.isfinite(number):
        raise ProposalError(f"{what} {value!r} is not a number")
    return number


def _r(value: Any, digits: int = 2) -> float | None:
    """Rounded float for the model (None for missing values) - keeps tool results short."""
    try:
        f = float(value)
    except TypeError, ValueError:
        return None
    return None if not math.isfinite(f) else round(f, digits)


@dataclass
class PortfolioFigures:
    """Read-only figures of the portfolio at today's prices (computed once per agent turn)."""

    db: PortfolioDB
    load: Callable[[PortfolioDB], Snapshot] = build_snapshot
    _snap: Snapshot | None = field(default=None, init=False, repr=False)

    @property
    def snap(self) -> Snapshot:
        if self._snap is None:
            self._snap = self.load(self.db)
        return self._snap

    def _envelopes(self) -> dict[int, str]:
        acc = self.db.accounts()
        return dict(zip(acc["id"].astype(int), acc["envelope"], strict=True))

    def overview(self) -> dict[str, Any]:
        snap = self.snap
        flows = an.portfolio_flows(snap.transactions, snap.portfolio_ids)
        value = snap.portfolio_value
        dated = [(d, -f) for d, f in zip(flows["date"], flows["net_flow"], strict=True)]
        invested = float(flows["net_flow"].sum())
        alloc = an.allocation(snap.sleeves, snap.sleeve_values)
        monthly = float(self.db.monthly_dca())
        plan = an.next_dca(alloc, monthly) if not alloc.empty else alloc
        names = snap.instruments.set_index("id")["name"]
        active = snap.sleeves.set_index("id")["active_instrument_id"]
        pos = snap.positions.assign(envelope=snap.positions["account_id"].map(self._envelopes()))
        total = float(pos["value"].sum())
        return {
            "date": snap.today.isoformat(),
            "invested_portfolio_eur": _r(value),
            "savings_and_current_accounts_eur": _r(total - value),
            "net_invested_eur": _r(invested),
            "gain_eur": _r(value - invested),
            "annual_return_money_weighted": _r(an.xirr([*dated, (snap.today, value)]), 4),
            "monthly_dca_eur": _r(monthly),
            "allocation": [
                {
                    "sleeve": r.name,
                    "role": r.role,
                    "risk": r.risk,
                    "target": _r(r.target, 4),
                    "actual": _r(r.actual, 4),
                    "value_eur": _r(r.value),
                    "gap_eur": _r(r.gap_eur),  # positive = above target
                    "active_instrument": (
                        names.get(int(active[r.id])) if pd.notna(active.get(r.id)) else None
                    ),
                    "next_dca_dynamic_eur": _r(plan.loc[i, "dca"]) if "dca" in plan else None,
                    "held_in": sorted(set(pos.loc[pos["sleeve_id"] == r.id, "account"])),
                }
                for i, r in enumerate(alloc.itertuples())
            ],
            "value_by_envelope_eur": {
                str(k): _r(v) for k, v in pos.groupby("envelope")["value"].sum().items()
            },
            "missing_prices": sorted(set(snap.missing_prices["instrument"])),
        }

    def positions(self, sleeve: str = "", account: str = "") -> list[dict[str, Any]]:
        pos = self.snap.positions.copy()
        pos["envelope"] = pos["account_id"].map(self._envelopes())
        if sleeve:
            pos = pos[pos["sleeve"].str.casefold().str.contains(sleeve.casefold(), regex=False)]
        if account:
            pos = pos[pos["account"].str.casefold().str.contains(account.casefold(), regex=False)]
        pos = pos.sort_values("value", ascending=False)
        return [
            {
                "instrument": r.instrument,
                "ticker": r.ticker or None,
                "sleeve": r.sleeve,
                "account": r.account,
                "envelope": r.envelope,
                "units": _r(r.units, 6),
                "avg_cost_eur": _r(r.cost / r.units) if r.units else None,
                "price_eur": _r(r.price, 4),
                "value_eur": _r(r.value),
                "cost_eur": _r(r.cost),
                "unrealised_gain_eur": _r(r.gain),
                "unrealised_gain_pct": _r(r.gain_pct, 4),
                "price_date": str(r.price_date) if pd.notna(r.price_date) else None,
            }
            for r in pos.itertuples()
        ]

    def performance(self) -> list[dict[str, Any]]:
        snap = self.snap
        perf = an.sleeve_performance(snap.transactions, snap.sleeve_values, snap.today)
        names = snap.sleeves.set_index("id")["name"]
        perf = perf[perf["sleeve_id"].isin(snap.portfolio_ids)]
        return [
            {
                "sleeve": names.get(int(r.sleeve_id)),
                "status": "held" if r.value > 0.005 else "sold",
                "value_eur": _r(r.value),
                "money_in_eur": _r(r.money_in),
                "money_out_eur": _r(r.money_out),
                "dividends_eur": _r(r.dividends),
                "gain_eur": _r(r.gain),
                "gain_on_money_in": _r(r.total_return, 4),
                "annual_return_money_weighted": _r(r.annual_return, 4),
                "since": str(r.first_flow) if pd.notna(r.first_flow) else None,
            }
            for r in perf.itertuples()
        ]


FIGURE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_portfolio_overview",
            "description": "Today's portfolio: value, net invested, gain, money-weighted "
            "annual return, monthly DCA, value by envelope and, per sleeve, target vs actual "
            "weight, value, gap in euros (positive = above target), active instrument and "
            "this month's dynamic-DCA amount. Call it for any allocation / rebalancing / "
            "arbitrage question.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_positions",
            "description": "Lines held: instrument, sleeve, account, envelope (PEA / CTO / "
            "AV / Savings), units, average cost, price, value, unrealised gain. Optional "
            "filters (partial names).",
            "parameters": {
                "type": "object",
                "properties": {
                    "sleeve": {"type": "string", "description": "Sleeve name filter"},
                    "account": {"type": "string", "description": "Account name filter"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sleeve_performance",
            "description": "Per sleeve: money in / out, dividends, gain, gain on money in "
            "and money-weighted annual return (sold sleeves included).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass
class PortfolioToolbox:
    db: PortfolioDB
    today: date = field(default_factory=date.today)
    figures: PortfolioFigures | None = None  # set only when the user shares them
    proposal: Proposal | None = None

    # ------------------------------------------------------------------ reference
    def reference(self) -> dict[str, Any]:
        sleeves = self.db.sleeves()
        instruments = self.db.instruments()
        active = instruments.set_index("id")["name"]
        return {
            "today": self.today.isoformat(),
            "transaction_types": KIND_RULES,
            "accounts": [
                {"name": r.name, "envelope": r.envelope} for r in self.db.accounts().itertuples()
            ],
            "sleeves": [
                {
                    "name": r.name,
                    "active_instrument": (
                        active.get(int(r.active_instrument_id))
                        if pd.notna(r.active_instrument_id)
                        else None
                    ),
                }
                for r in sleeves.itertuples()
            ],
            "instruments": [
                {
                    "name": r.name,
                    "ticker": r.ticker or None,
                    "isin": r.isin or None,
                    "sleeve": r.sleeve,
                    "pricing": r.pricing,
                }
                for r in instruments.itertuples()
            ],
        }

    # ------------------------------------------------------------------ proposal
    def _instrument(self, row: dict[str, Any], new: list[dict[str, Any]], sleeves: dict) -> tuple:
        """(instrument_id, display name, sleeve_id, sleeve name, warning) for a row."""
        instruments = self.db.instruments()
        ref = str(row.get("instrument") or "").strip()
        isin = str(row.get("isin") or "").strip().upper()
        ticker = str(row.get("ticker") or "").strip().upper()
        sleeve_name = str(row.get("sleeve") or "").strip()
        if not ref and not isin and not ticker:
            if not sleeve_name:
                raise ProposalError("Give an instrument, or a sleeve for a sleeve-level flow")
            sid = _match(sleeve_name, sleeves, "sleeve")
            return None, "—", sid, self._sleeve_name(sid), None
        for key in (isin, ticker, ref.upper()):
            if not key:
                continue
            hit = instruments[
                (instruments["isin"].fillna("").str.upper() == key)
                | (instruments["ticker"].fillna("").str.upper() == key)
            ]
            if not hit.empty:
                return self._known(self._pick(hit, key, sleeve_name, sleeves), sleeve_name, sleeves)
        if ref:
            pool = instruments
            if sleeve_name:  # the same name stem may exist in two sleeves (e.g. "Euro fund")
                sid = _match(sleeve_name, sleeves, "sleeve")
                in_sleeve = instruments[instruments["sleeve_id"] == sid]
                pool = in_sleeve if not in_sleeve.empty else instruments
            names = {r.name: r for r in pool.itertuples(index=False)}
            try:
                found = _match(ref, names, "instrument")
                return self._known(pd.Series(found._asdict()), sleeve_name, sleeves)
            except ProposalError:
                pass
        # Not in the database: a new instrument, created only on approval.
        if not sleeve_name:
            raise ProposalError(
                f"Instrument {ref or isin or ticker!r} is not in the portfolio: give its "
                "sleeve (and ISIN or Yahoo ticker) to create it, or ask the user"
            )
        if not isin and not ticker:
            raise ProposalError(f"New instrument {ref!r}: give its ISIN or Yahoo ticker")
        if isin and not is_isin(isin):
            raise ProposalError(f"{isin!r} is not a valid ISIN")
        sid = _match(sleeve_name, sleeves, "sleeve")
        for i, spec in enumerate(new):
            if (isin and spec["isin"] == isin) or (ticker and spec["ticker"] == ticker):
                return -i - 1, spec["name"], sid, self._sleeve_name(sid), "new instrument"
        new.append(
            {
                "name": ref or ticker or isin,
                "isin": isin or None,
                "ticker": ticker or None,
                "sleeve_id": sid,
            }
        )
        return -len(new), new[-1]["name"], sid, self._sleeve_name(sid), "new instrument"

    def _pick(self, hit: pd.DataFrame, key: str, sleeve_name: str, sleeves: dict) -> pd.Series:
        """One instrument among those sharing an ISIN / ticker (the same fund can be held
        for two sleeves, e.g. gold for the Gold and the Enhanced Brown sleeves)."""
        if len(hit) == 1:
            return hit.iloc[0]
        if sleeve_name:
            sub = hit[hit["sleeve_id"] == _match(sleeve_name, sleeves, "sleeve")]
            if len(sub) == 1:
                return sub.iloc[0]
        choices = ", ".join(f"{r.name} ({r.sleeve})" for r in hit.itertuples(index=False))
        raise ProposalError(f"{key} is held for several sleeves: {choices}. Give the sleeve.")

    def _sleeve_name(self, sleeve_id: int) -> str:
        return str(self.db.sleeves().set_index("id").loc[sleeve_id, "name"])

    def _known(self, inst: pd.Series, sleeve_name: str, sleeves: dict) -> tuple:
        sid = int(inst["sleeve_id"])
        if sleeve_name and _match(sleeve_name, sleeves, "sleeve") != sid:
            raise ProposalError(
                f"{inst['name']} belongs to the {self._sleeve_name(sid)} sleeve, "
                f"not {sleeve_name!r}"
            )
        return int(inst["id"]), str(inst["name"]), sid, self._sleeve_name(sid), None

    def _duplicate(self, r: ProposedRow, existing: pd.DataFrame) -> bool:
        if existing.empty or (r.instrument_id is not None and r.instrument_id < 0):
            return False
        same = existing[
            (existing["date"] == r.date)
            & (existing["account_id"] == r.account_id)
            & (existing["kind"] == r.kind)
            & ((existing["amount"] - r.amount).abs() <= DUPLICATE_TOLERANCE_EUR)
        ]
        if r.instrument_id is not None:
            same = same[same["instrument_id"] == r.instrument_id]
        return not same.empty

    def propose(self, transactions: list[dict[str, Any]]) -> dict[str, Any]:
        if not transactions:
            raise ProposalError("No transaction given")
        accounts = dict(zip(self.db.accounts()["name"], self.db.accounts()["id"], strict=True))
        sleeves = dict(zip(self.db.sleeves()["name"], self.db.sleeves()["id"], strict=True))
        names = {int(v): k for k, v in accounts.items()}
        kinds = {k.casefold(): k for k in KINDS}
        existing = self.db.transactions()
        manual = self.db.manual_instrument_ids()
        rows, errors, new = [], [], []
        for n, raw in enumerate(transactions, start=1):
            try:
                kind = kinds.get(str(raw.get("kind") or "").strip().casefold())
                if kind is None:
                    raise ProposalError(f"Unknown type {raw.get('kind')!r} ({', '.join(KINDS)})")
                try:
                    day = date.fromisoformat(str(raw.get("date") or "")[:10])
                except ValueError:
                    raise ProposalError(f"Date {raw.get('date')!r} is not YYYY-MM-DD") from None
                if day > self.today:
                    raise ProposalError(f"Date {day} is in the future")
                account_id = int(_match(str(raw.get("account") or ""), accounts, "account"))
                iid, label, sid, sleeve, warning = self._instrument(raw, new, sleeves)
                amount = _number(raw.get("amount_eur", raw.get("amount")), "amount in euros")
                quantity = _number(raw.get("quantity"), "quantity", required=False)
                row = ProposedRow(
                    date=day,
                    kind=kind,
                    account_id=account_id,
                    account=names[account_id],
                    sleeve_id=sid,
                    sleeve=sleeve,
                    instrument_id=iid,
                    instrument=label,
                    amount=float(amount or 0.0),
                    quantity=quantity,
                    comment=str(raw.get("comment") or "").strip(),
                    warnings=tuple(w for w in [warning] if w),
                )
                row.transaction().validate(manual=iid in manual)
                if self._duplicate(row, existing):
                    row = replace(row, warnings=(*row.warnings, DUPLICATE_WARNING))
                rows.append(row)
            except (ProposalError, PortfolioDataError) as exc:
                errors.append(f"row {n}: {exc}")
        if errors:
            self.proposal = None
            return {"status": "rejected", "errors": errors, "added": 0}
        self.proposal = Proposal(rows, new)
        return {
            "status": "awaiting_user_approval",
            "added": 0,
            "rows": [
                {
                    "date": r.date.isoformat(),
                    "type": r.kind,
                    "instrument": r.instrument,
                    "quantity": r.quantity,
                    "amount_eur": r.amount,
                    "account": r.account,
                    "sleeve": r.sleeve,
                    "comment": r.comment,
                    "warnings": list(r.warnings),
                }
                for r in rows
            ],
            "next_step": (
                "Nothing has been written. Show the user a recap table of these rows (and any "
                "warnings) and ask them to check it and click 'Add' on the approval card in "
                "the sidebar, or tell you what to change."
            ),
        }

    # ------------------------------------------------------------------ dispatch
    def ollama_tools(self) -> list[dict[str, Any]]:
        row_schema = {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Trade date, YYYY-MM-DD"},
                "kind": {"type": "string", "enum": list(KINDS)},
                "account": {"type": "string", "description": "Account name (reference list)"},
                "instrument": {
                    "type": "string",
                    "description": "Instrument name, ticker or ISIN (reference list); empty "
                    "for a sleeve-level flow",
                },
                "isin": {"type": "string", "description": "ISIN, if known"},
                "ticker": {"type": "string", "description": "Yahoo ticker, if known"},
                "sleeve": {
                    "type": "string",
                    "description": "Sleeve: required for a new instrument or a flow without "
                    "instrument",
                },
                "amount_eur": {
                    "type": "number",
                    "description": "Positive euros: Buy = total paid incl. fees, Sell = net "
                    "received",
                },
                "quantity": {"type": "number", "description": "Units (Buy / Sell)"},
                "comment": {"type": "string", "description": "Short note (fees, FX rate...)"},
            },
            "required": ["date", "kind", "account", "amount_eur"],
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_portfolio_reference",
                    "description": "Today's date, transaction types and their rules, account "
                    "names, sleeves (with the active instrument) and instruments (name, "
                    "ticker, ISIN, sleeve). Call it first.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "propose_transactions",
                    "description": "Validate transactions and put them on an approval card "
                    "for the user. NEVER writes: only the user's click adds them. A new "
                    "proposal replaces the previous one.",
                    "parameters": {
                        "type": "object",
                        "properties": {"transactions": {"type": "array", "items": row_schema}},
                        "required": ["transactions"],
                    },
                },
            },
        ]
        return tools + (FIGURE_TOOLS if self.figures is not None else [])

    def execute(self, name: str, arguments: dict[str, Any] | None) -> str:
        args = arguments or {}
        try:
            if name == "get_portfolio_reference":
                result: Any = self.reference()
            elif name in {"get_portfolio_overview", "get_positions", "get_sleeve_performance"}:
                if self.figures is None:
                    raise ProposalError("The user has not shared their figures with the agent")
                if name == "get_portfolio_overview":
                    result = self.figures.overview()
                elif name == "get_positions":
                    result = self.figures.positions(
                        str(args.get("sleeve") or ""), str(args.get("account") or "")
                    )
                else:
                    result = self.figures.performance()
            elif name == "propose_transactions":
                rows = args.get("transactions") or []
                if isinstance(rows, str):  # some small models send the array as JSON text
                    rows = json.loads(rows)
                if isinstance(rows, dict):
                    rows = [rows]
                result = self.propose(list(rows))
            else:
                result = {"error": f"Unknown tool {name!r}"}
        except (ProposalError, json.JSONDecodeError, TypeError) as exc:
            logger.info("Portfolio tool %s failed: %s", name, exc)
            result = {"error": str(exc)}
        return json.dumps(result, default=str, ensure_ascii=False)


def reference_markdown(ref: dict[str, Any]) -> str:
    """Compact reference for context-injection mode (no tools)."""
    lines = [f"Today: {ref['today']}", "", "Accounts:"]
    lines += [f"- {a['name']} ({a['envelope']})" for a in ref["accounts"]]
    lines += ["", "Instruments (name | ticker | ISIN | sleeve):"]
    lines += [
        f"- {i['name']} | {i['ticker']} | {i['isin']} | {i['sleeve']}" for i in ref["instruments"]
    ]
    return "\n".join(lines)

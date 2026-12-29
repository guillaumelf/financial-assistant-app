"""Local SQLite store of the Portfolio Tracker.

The database holds personal data (accounts, holdings, transactions, budget): it lives in the
git-ignored ``data/`` folder and is never committed. Defaults (sleeves, instruments, budget
labels) come from ``config/portfolio_defaults.json`` on first launch.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = ROOT / "data" / "portfolio.db"
DEFAULTS_PATH = ROOT / "config" / "portfolio_defaults.json"

ENVELOPES = ("PEA", "CTO", "AV", "Savings", "Current", "Other")
KINDS = ("Buy", "Sell", "Dividend", "Interest", "Fee", "Deposit", "Withdrawal", "Opening")
RISKS = ("Offensive", "Defensive")
ROLES = ("Core", "Satellite")
PRICING = ("market", "manual")  # market: justETF by ISIN, Yahoo fallback
BUDGET_KINDS = ("Income", "Expense")
WEIGHT_EPS = 1e-9

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    envelope TEXT NOT NULL,
    broker TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS sleeves (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    target REAL NOT NULL DEFAULT 0 CHECK (target >= 0 AND target <= 1),
    risk TEXT NOT NULL DEFAULT 'Offensive',
    role TEXT NOT NULL DEFAULT 'Core',
    asset_class TEXT NOT NULL DEFAULT '',
    in_portfolio INTEGER NOT NULL DEFAULT 1,
    active_instrument_id INTEGER REFERENCES instruments(id) ON DELETE SET NULL,
    sort_order INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS instruments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    isin TEXT,
    ticker TEXT UNIQUE,
    exchange TEXT NOT NULL DEFAULT '',
    sleeve_id INTEGER NOT NULL REFERENCES sleeves(id) ON DELETE RESTRICT,
    pricing TEXT NOT NULL DEFAULT 'market'
);
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE RESTRICT,
    sleeve_id INTEGER NOT NULL REFERENCES sleeves(id) ON DELETE RESTRICT,
    instrument_id INTEGER REFERENCES instruments(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    quantity REAL,
    comment TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'manual'
);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date);
CREATE TABLE IF NOT EXISTS valuations (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    instrument_id INTEGER NOT NULL REFERENCES instruments(id) ON DELETE CASCADE,
    value REAL NOT NULL CHECK (value >= 0),
    UNIQUE (date, account_id, instrument_id)
);
CREATE TABLE IF NOT EXISTS budget (
    id INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    kind TEXT NOT NULL,
    amount REAL NOT NULL DEFAULT 0 CHECK (amount >= 0),
    sort_order INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class PortfolioDataError(ValueError):
    """Invalid user input (weights, transaction fields, references)."""


def check_weights(targets: Iterable[float]) -> float:
    """Total target weight; raises if a weight is outside [0, 1] or the total exceeds 100%."""
    values = [float(t) for t in targets]
    if any(math.isnan(t) or t < 0 or t > 1 for t in values):
        raise PortfolioDataError("Every target weight must be between 0% and 100%")
    total = sum(values)
    if total > 1 + WEIGHT_EPS:
        raise PortfolioDataError(f"Target weights add up to {total:.1%}: they may not exceed 100%")
    return total


@dataclass(frozen=True)
class Transaction:
    date: date
    account_id: int
    sleeve_id: int
    kind: str
    amount: float
    instrument_id: int | None = None
    quantity: float | None = None
    comment: str = ""
    source: str = "manual"

    def validate(self, manual: bool = False) -> None:
        """``manual``: the instrument is valued by hand (euro fund, SCPI, a global sleeve
        line) - a Buy / Sell / Opening needs no quantity there."""
        if self.kind not in KINDS:
            raise PortfolioDataError(f"Unknown transaction type {self.kind!r}")
        if not math.isfinite(self.amount) or self.amount < 0:
            raise PortfolioDataError("The amount must be a positive number of euros")
        if self.quantity is not None and not math.isfinite(self.quantity):
            raise PortfolioDataError("The quantity must be a number")
        needs_quantity = (
            self.kind in ("Buy", "Sell", "Opening")
            and self.instrument_id is not None
            and not manual
        )
        if needs_quantity and (self.quantity is None or self.quantity <= 0):
            raise PortfolioDataError(f"A {self.kind.lower()} of an instrument needs a quantity")
        if self.kind == "Opening" and self.instrument_id is None:
            raise PortfolioDataError("An opening position needs an instrument")


def _name(conn: sqlite3.Connection, table: str, row_id: int) -> str:
    """Display name of a row (``table`` is one of our own table names, never user input)."""
    row = conn.execute(f"SELECT name FROM {table} WHERE id = ?", (row_id,)).fetchone()
    return str(row[0]) if row else f"#{row_id}"


def _none(value: Any) -> Any:
    """pandas missing values (NaN, NaT, NA) -> None for SQLite."""
    if value is None:
        return None
    try:
        return None if pd.isna(value) else value
    except TypeError, ValueError:
        return value


class PortfolioDB:
    """Thin repository over the SQLite file; every method opens its own connection."""

    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            # Phase 1 databases called market pricing "yahoo".
            conn.execute("UPDATE instruments SET pricing = 'market' WHERE pricing = 'yahoo'")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _frame(self, sql: str, params: Iterable[Any] = ()) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(sql, conn, params=tuple(params))

    # ------------------------------------------------------------------ defaults
    def is_empty(self) -> bool:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM sleeves").fetchone()[0] == 0

    def seed_defaults(self, defaults: Mapping | None = None) -> None:
        """Write the default sleeves, instruments and budget labels into an empty database."""
        if not self.is_empty():
            return
        raw = defaults if defaults is not None else load_defaults()
        check_weights(s["target"] for s in raw["sleeves"])
        with self._conn() as conn:
            for order, s in enumerate(raw["sleeves"]):
                conn.execute(
                    "INSERT INTO sleeves (name, target, risk, role, asset_class, in_portfolio,"
                    " sort_order) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        s["name"],
                        float(s["target"]),
                        s.get("risk", "Offensive"),
                        s.get("role", "Core"),
                        s.get("asset_class", ""),
                        int(s.get("in_portfolio", True)),
                        order,
                    ),
                )
            sleeve_ids = dict(conn.execute("SELECT name, id FROM sleeves").fetchall())
            for i in raw["instruments"]:
                conn.execute(
                    "INSERT INTO instruments (name, isin, ticker, exchange, sleeve_id, pricing)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        i["name"],
                        i.get("isin"),
                        i.get("ticker"),
                        i.get("exchange", ""),
                        sleeve_ids[i["sleeve"]],
                        i.get("pricing", "market"),
                    ),
                )
            tickers = dict(conn.execute("SELECT ticker, id FROM instruments").fetchall())
            for s in raw["sleeves"]:
                if s.get("active"):
                    conn.execute(
                        "UPDATE sleeves SET active_instrument_id = ? WHERE name = ?",
                        (tickers[s["active"]], s["name"]),
                    )
            for order, b in enumerate(raw.get("budget", [])):
                conn.execute(
                    "INSERT INTO budget (label, kind, amount, sort_order) VALUES (?, ?, ?, ?)",
                    (b["label"], b["kind"], float(b.get("amount", 0)), order),
                )

    # ------------------------------------------------------------------ settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ------------------------------------------------------------------ reads
    def accounts(self) -> pd.DataFrame:
        return self._frame("SELECT id, name, envelope, broker FROM accounts ORDER BY name")

    def sleeves(self) -> pd.DataFrame:
        return self._frame(
            "SELECT s.id, s.name, s.target, s.risk, s.role, s.asset_class, s.in_portfolio,"
            " s.active_instrument_id, i.name AS active_instrument, s.sort_order"
            " FROM sleeves s LEFT JOIN instruments i ON i.id = s.active_instrument_id"
            " ORDER BY s.sort_order, s.id"
        )

    def instruments(self) -> pd.DataFrame:
        return self._frame(
            "SELECT i.id, i.name, i.isin, i.ticker, i.exchange, i.sleeve_id, s.name AS sleeve,"
            " i.pricing FROM instruments i JOIN sleeves s ON s.id = i.sleeve_id"
            " ORDER BY s.sort_order, i.name"
        )

    def budget(self) -> pd.DataFrame:
        return self._frame("SELECT id, label, kind, amount FROM budget ORDER BY sort_order, id")

    def transactions(self) -> pd.DataFrame:
        df = self._frame(
            "SELECT t.id, t.date, t.account_id, a.name AS account, a.envelope, t.sleeve_id,"
            " s.name AS sleeve, t.instrument_id, i.name AS instrument, i.ticker, t.kind,"
            " t.amount, t.quantity, t.comment, t.source FROM transactions t"
            " JOIN accounts a ON a.id = t.account_id JOIN sleeves s ON s.id = t.sleeve_id"
            " LEFT JOIN instruments i ON i.id = t.instrument_id ORDER BY t.date DESC, t.id DESC"
        )
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def valuations(self) -> pd.DataFrame:
        df = self._frame(
            "SELECT v.id, v.date, v.account_id, a.name AS account, v.instrument_id,"
            " i.name AS instrument, v.value FROM valuations v"
            " JOIN accounts a ON a.id = v.account_id JOIN instruments i ON i.id = v.instrument_id"
            " ORDER BY v.date DESC"
        )
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def monthly_dca(self) -> float:
        """Income minus expenses of the budget table: the amount to invest this month."""
        b = self.budget()
        sign = b["kind"].map({"Income": 1.0, "Expense": -1.0}).fillna(0.0)
        return float((sign * b["amount"]).sum())

    # ------------------------------------------------------------------ writes
    def get_or_create_account(self, name: str, envelope: str, broker: str = "") -> int:
        if envelope not in ENVELOPES:
            raise PortfolioDataError(f"Unknown envelope {envelope!r}")
        with self._conn() as conn:
            row = conn.execute("SELECT id FROM accounts WHERE name = ?", (name,)).fetchone()
            if row:
                return int(row[0])
            cur = conn.execute(
                "INSERT INTO accounts (name, envelope, broker) VALUES (?, ?, ?)",
                (name, envelope, broker),
            )
            return int(cur.lastrowid)

    def add_instrument(
        self,
        name: str,
        sleeve_id: int,
        ticker: str | None = None,
        isin: str | None = None,
        exchange: str = "",
        pricing: str = "market",
    ) -> int:
        if pricing not in PRICING:
            raise PortfolioDataError(f"Unknown pricing {pricing!r}")
        with self._conn() as conn:
            if ticker:
                row = conn.execute(
                    "SELECT id FROM instruments WHERE ticker = ?", (ticker,)
                ).fetchone()
                if row:
                    return int(row[0])
            cur = conn.execute(
                "INSERT INTO instruments (name, isin, ticker, exchange, sleeve_id, pricing)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (name, isin, ticker, exchange, sleeve_id, pricing),
            )
            return int(cur.lastrowid)

    def manual_instrument_ids(self) -> set[int]:
        """Instruments valued by hand (no quantity needed on their trades)."""
        inst = self.instruments()
        return set(inst.loc[inst["pricing"] == "manual", "id"].astype(int))

    def add_transaction(self, tx: Transaction) -> int:
        tx.validate(manual=tx.instrument_id in self.manual_instrument_ids())
        with self._conn() as conn:
            return self._insert_transaction(conn, tx)

    def add_transactions(
        self, txs: Sequence[Transaction], new_instruments: Sequence[dict[str, Any]] = ()
    ) -> list[int]:
        """Add several transactions at once (all or nothing), after creating
        ``new_instruments`` (dicts: name, sleeve_id, ticker, isin). A transaction whose
        ``instrument_id`` is negative refers to ``new_instruments[-instrument_id - 1]``."""
        manual = self.manual_instrument_ids()
        for tx in txs:
            tx.validate(manual=tx.instrument_id in manual)
        with self._conn() as conn:
            created = []
            for spec in new_instruments:
                cur = conn.execute(
                    "INSERT INTO instruments (name, ticker, isin, sleeve_id, pricing)"
                    " VALUES (?, ?, ?, ?, 'market')",
                    (spec["name"], spec.get("ticker") or None, spec.get("isin") or None,
                     int(spec["sleeve_id"])),
                )  # fmt: skip
                created.append(int(cur.lastrowid))
            ids = []
            for tx in txs:
                if tx.instrument_id is not None and tx.instrument_id < 0:
                    tx = replace(tx, instrument_id=created[-tx.instrument_id - 1])
                ids.append(self._insert_transaction(conn, tx))
            return ids

    @staticmethod
    def _insert_transaction(conn: sqlite3.Connection, tx: Transaction) -> int:
        if tx.instrument_id is not None:
            row = conn.execute(
                "SELECT sleeve_id FROM instruments WHERE id = ?", (tx.instrument_id,)
            ).fetchone()
            if row is None:
                raise PortfolioDataError("Unknown instrument")
            if int(row[0]) != tx.sleeve_id:
                raise PortfolioDataError("The instrument belongs to another sleeve")
        cur = conn.execute(
            "INSERT INTO transactions (date, account_id, sleeve_id, instrument_id, kind,"
            " amount, quantity, comment, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tx.date.isoformat(),
                tx.account_id,
                tx.sleeve_id,
                tx.instrument_id,
                tx.kind,
                float(tx.amount),
                tx.quantity,
                tx.comment,
                tx.source,
            ),
        )
        return int(cur.lastrowid)

    def delete_transactions(self, ids: Iterable[int]) -> int:
        ids = [int(i) for i in ids]
        if not ids:
            return 0
        with self._conn() as conn:
            marks = ",".join("?" * len(ids))
            return conn.execute(f"DELETE FROM transactions WHERE id IN ({marks})", ids).rowcount

    def delete_imported(self) -> int:
        with self._conn() as conn:
            return conn.execute("DELETE FROM transactions WHERE source = 'import'").rowcount

    def set_valuation(self, day: date, account_id: int, instrument_id: int, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise PortfolioDataError("A valuation must be a positive number of euros")
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO valuations (date, account_id, instrument_id, value)"
                " VALUES (?, ?, ?, ?) ON CONFLICT(date, account_id, instrument_id)"
                " DO UPDATE SET value = excluded.value",
                (day.isoformat(), account_id, instrument_id, float(value)),
            )

    def save_sleeves(self, edited: pd.DataFrame) -> None:
        """Upsert the edited sleeve table (rows without id are new, missing ids are deleted)."""
        rows = edited.dropna(subset=["name"])
        rows = rows[rows["name"].astype(str).str.strip() != ""]
        check_weights(rows["target"].fillna(0.0))
        if rows["name"].duplicated().any():
            raise PortfolioDataError("Two sleeves have the same name")
        for col, allowed in (("risk", RISKS), ("role", ROLES)):
            bad = set(rows[col].dropna()) - set(allowed)
            if bad:
                raise PortfolioDataError(f"Unknown {col}: {', '.join(sorted(bad))}")
        with self._conn() as conn:
            keep = {int(i) for i in rows["id"].dropna()}
            existing = {r[0] for r in conn.execute("SELECT id FROM sleeves")}
            for sid in existing - keep:
                try:
                    conn.execute("DELETE FROM sleeves WHERE id = ?", (sid,))
                except sqlite3.IntegrityError as exc:
                    raise PortfolioDataError(
                        f"Sleeve {_name(conn, 'sleeves', sid)!r} still has instruments or "
                        "transactions: move or delete them first"
                    ) from exc
            for order, r in enumerate(rows.itertuples(index=False)):
                in_portfolio = _none(r.in_portfolio)
                values = (
                    str(r.name).strip(),
                    float(_none(r.target) or 0.0),
                    _none(r.risk) or "Offensive",
                    _none(r.role) or "Core",
                    _none(r.asset_class) or "",
                    1 if in_portfolio is None else int(bool(in_portfolio)),
                    order,
                )
                if _none(r.id) is None:
                    conn.execute(
                        "INSERT INTO sleeves (name, target, risk, role, asset_class,"
                        " in_portfolio, sort_order) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        values,
                    )
                else:
                    conn.execute(
                        "UPDATE sleeves SET name = ?, target = ?, risk = ?, role = ?,"
                        " asset_class = ?, in_portfolio = ?, sort_order = ? WHERE id = ?",
                        (*values, int(r.id)),
                    )

    def set_active_instrument(self, sleeve_id: int, instrument_id: int | None) -> None:
        with self._conn() as conn:
            if instrument_id is not None:
                row = conn.execute(
                    "SELECT sleeve_id FROM instruments WHERE id = ?", (instrument_id,)
                ).fetchone()
                if row is None or int(row[0]) != sleeve_id:
                    raise PortfolioDataError("The active instrument must belong to the sleeve")
            conn.execute(
                "UPDATE sleeves SET active_instrument_id = ? WHERE id = ?",
                (instrument_id, sleeve_id),
            )

    def save_instruments(self, edited: pd.DataFrame, sleeve_ids: Mapping[str, int]) -> None:
        """Upsert the edited instrument table (``sleeve`` given by name)."""
        rows = edited.dropna(subset=["name"])
        rows = rows[rows["name"].astype(str).str.strip() != ""]
        tickers = rows["ticker"].dropna().astype(str).str.strip()
        tickers = tickers[tickers != ""]
        if tickers.duplicated().any():
            raise PortfolioDataError("Two instruments have the same ticker")
        unknown = set(rows["sleeve"].dropna()) - set(sleeve_ids)
        if rows["sleeve"].isna().any() or unknown:
            raise PortfolioDataError("Every instrument needs an existing sleeve")
        bad = set(rows["pricing"].dropna()) - set(PRICING)
        if bad:
            raise PortfolioDataError(f"Unknown pricing: {', '.join(sorted(bad))}")
        with self._conn() as conn:
            keep = {int(i) for i in rows["id"].dropna()}
            existing = {r[0] for r in conn.execute("SELECT id FROM instruments")}
            for iid in existing - keep:
                try:
                    conn.execute("DELETE FROM instruments WHERE id = ?", (iid,))
                except sqlite3.IntegrityError as exc:
                    raise PortfolioDataError(
                        f"Instrument {_name(conn, 'instruments', iid)!r} has transactions: "
                        "delete or move them first"
                    ) from exc
            for r in rows.itertuples(index=False):
                ticker = (str(_none(r.ticker) or "").strip()) or None
                values = (
                    str(r.name).strip(),
                    (str(_none(r.isin) or "").strip()) or None,
                    ticker,
                    _none(r.exchange) or "",
                    sleeve_ids[r.sleeve],
                    _none(r.pricing) or "market",
                )
                if _none(r.id) is None:
                    conn.execute(
                        "INSERT INTO instruments (name, isin, ticker, exchange, sleeve_id,"
                        " pricing) VALUES (?, ?, ?, ?, ?, ?)",
                        values,
                    )
                else:
                    try:
                        conn.execute(
                            "UPDATE instruments SET name = ?, isin = ?, ticker = ?, exchange = ?,"
                            " sleeve_id = ?, pricing = ? WHERE id = ?",
                            (*values, int(r.id)),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise PortfolioDataError(str(exc)) from exc
            # A sleeve's active instrument must stay inside the sleeve.
            conn.execute(
                "UPDATE sleeves SET active_instrument_id = NULL WHERE active_instrument_id IS NOT"
                " NULL AND active_instrument_id NOT IN (SELECT id FROM instruments i"
                " WHERE i.sleeve_id = sleeves.id)"
            )

    def save_budget(self, edited: pd.DataFrame) -> None:
        rows = edited.dropna(subset=["label"])
        rows = rows[rows["label"].astype(str).str.strip() != ""]
        bad = set(rows["kind"].dropna()) - set(BUDGET_KINDS)
        if bad or rows["kind"].isna().any():
            raise PortfolioDataError("Each budget line is an Income or an Expense")
        amounts = rows["amount"].fillna(0.0).astype(float)
        if (amounts < 0).any():
            raise PortfolioDataError("Budget amounts are positive (the type gives the sign)")
        with self._conn() as conn:
            conn.execute("DELETE FROM budget")
            lines = zip(rows.itertuples(index=False), amounts, strict=True)
            for order, (r, amount) in enumerate(lines):
                conn.execute(
                    "INSERT INTO budget (label, kind, amount, sort_order) VALUES (?, ?, ?, ?)",
                    (str(r.label).strip(), r.kind, float(amount), order),
                )

    def save_accounts(self, edited: pd.DataFrame) -> None:
        """Upsert the edited account table; an account with transactions cannot be deleted."""
        rows = edited.dropna(subset=["name"])
        rows = rows[rows["name"].astype(str).str.strip() != ""]
        if rows["name"].str.strip().duplicated().any():
            raise PortfolioDataError("Two accounts have the same name")
        bad = set(rows["envelope"].dropna()) - set(ENVELOPES)
        if bad or rows["envelope"].isna().any():
            raise PortfolioDataError(f"Each account needs an envelope among {', '.join(ENVELOPES)}")
        with self._conn() as conn:
            keep = {int(i) for i in rows["id"].dropna()}
            existing = {r[0] for r in conn.execute("SELECT id FROM accounts")}
            for aid in existing - keep:
                try:
                    conn.execute("DELETE FROM accounts WHERE id = ?", (aid,))
                except sqlite3.IntegrityError as exc:
                    raise PortfolioDataError(
                        f"Account {_name(conn, 'accounts', aid)!r} has transactions: move "
                        "them to another account in the transaction log first"
                    ) from exc
            for r in rows.itertuples(index=False):
                values = (str(r.name).strip(), r.envelope, str(_none(r.broker) or "").strip())
                if _none(r.id) is None:
                    conn.execute(
                        "INSERT INTO accounts (name, envelope, broker) VALUES (?, ?, ?)", values
                    )
                else:
                    conn.execute(
                        "UPDATE accounts SET name = ?, envelope = ?, broker = ? WHERE id = ?",
                        (*values, int(r.id)),
                    )

    def update_transactions(self, edited: pd.DataFrame) -> int:
        """Apply edits of existing transactions (date, account, type, amount, quantity, comment).

        Every row is validated like a new transaction; nothing is written if one is invalid.
        """
        current = self.transactions().set_index("id")
        changed: list[tuple[int, Transaction]] = []
        manual = self.manual_instrument_ids()
        for r in edited.itertuples(index=False):
            old = current.loc[int(r.id)]
            quantity = _none(r.quantity)
            tx = Transaction(
                date=pd.Timestamp(r.date).date(),
                account_id=int(r.account_id),
                sleeve_id=int(old["sleeve_id"]),
                instrument_id=None if pd.isna(old["instrument_id"]) else int(old["instrument_id"]),
                kind=str(r.kind),
                amount=float(_none(r.amount) or 0.0),
                quantity=None if quantity is None else float(quantity),
                comment=str(_none(r.comment) or ""),
                source=str(old["source"]),
            )
            tx.validate(manual=tx.instrument_id in manual)
            before = (
                old["date"],
                int(old["account_id"]),
                old["kind"],
                float(old["amount"]),
                _none(old["quantity"]),
                old["comment"],
            )
            after = (tx.date, tx.account_id, tx.kind, tx.amount, tx.quantity, tx.comment)
            if before != after:
                changed.append((int(r.id), tx))
        with self._conn() as conn:
            for tid, tx in changed:
                conn.execute(
                    "UPDATE transactions SET date = ?, account_id = ?, kind = ?, amount = ?,"
                    " quantity = ?, comment = ? WHERE id = ?",
                    (
                        tx.date.isoformat(),
                        tx.account_id,
                        tx.kind,
                        tx.amount,
                        tx.quantity,
                        tx.comment,
                        tid,
                    ),
                )
        return len(changed)


def load_defaults(path: Path = DEFAULTS_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)

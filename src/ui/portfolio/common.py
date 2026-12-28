"""Shared helpers of the Portfolio Tracker pages (database handle, editor versions, formats)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from src.portfolio.db import DEFAULT_DB_PATH, PortfolioDB

EURO = "€ %.2f"


@st.cache_resource(show_spinner=False)
def get_db() -> PortfolioDB:
    """The local database, created with the default sleeves on first launch."""
    db = PortfolioDB(DEFAULT_DB_PATH)
    db.seed_defaults()
    return db


def editor_key(name: str) -> str:
    """Widget key of a data editor; ``reset_editor`` gives it a fresh state after a save."""
    return f"pf_{name}_v{st.session_state.get(f'pf_{name}_version', 0)}"


def reset_editor(name: str) -> None:
    st.session_state[f"pf_{name}_version"] = st.session_state.get(f"pf_{name}_version", 0) + 1


@dataclass(frozen=True)
class Field:
    """One editable column of :func:`row_editor`."""

    key: str
    label: str
    kind: str = "text"  # text | number | select | checkbox
    options: tuple = ()
    width: float = 1.0
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    fmt: str | None = None
    help: str | None = None


def _widget(field: Field, value: Any, key: str, show_label: bool) -> Any:
    visibility = "visible" if show_label else "collapsed"
    if field.kind == "number":
        return st.number_input(
            field.label,
            value=float(value if value is not None and not pd.isna(value) else 0.0),
            min_value=field.min_value,
            max_value=field.max_value,
            step=field.step,
            format=field.fmt,
            key=key,
            help=field.help,
            label_visibility=visibility,
        )
    if field.kind == "select":
        options = list(field.options)
        return st.selectbox(
            field.label,
            options,
            index=options.index(value) if value in options else 0,
            key=key,
            help=field.help,
            label_visibility=visibility,
        )
    if field.kind == "checkbox":
        return st.checkbox(
            field.label,
            value=bool(value),
            key=key,
            help=field.help,
            label_visibility=visibility,
        )
    text = "" if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value)
    return st.text_input(
        field.label, value=text, key=key, help=field.help, label_visibility=visibility
    )


def row_editor(
    name: str,
    load: Callable[[], list[dict]],
    fields: list[Field],
    new_row: dict,
    add_label: str = "➕ Add a row",
) -> list[dict]:
    """Rows of plain widgets (one line per record, a 🗑️ box to remove it, a button to add one).

    Records keep their ``id`` (``None`` for new ones). Returns the rows the user kept, with
    the edited values; the caller saves them and calls :func:`reset_editor` (``name``) after.
    """
    version = editor_key(name)
    if version not in st.session_state:
        st.session_state[version] = load()
    rows: list[dict] = st.session_state[version]
    widths = [f.width for f in fields] + [0.4]
    kept: list[dict] = []
    for i, row in enumerate(rows):
        cols = st.columns(widths, vertical_alignment="bottom")
        edited = {"id": row.get("id")}
        for col, field in zip(cols, fields, strict=False):
            with col:
                edited[field.key] = _widget(
                    field, row.get(field.key), f"{version}_{field.key}_{i}", i == 0
                )
        with cols[-1]:
            removed = st.checkbox(
                "🗑️",
                key=f"{version}_del_{i}",
                help="Remove",
                label_visibility="visible" if i == 0 else "collapsed",
            )
        if not removed:
            kept.append(edited)
    if st.button(add_label, key=f"{version}_add"):
        rows.append(dict(new_row, id=None))
        st.rerun()
    return kept


def flash(message: str) -> None:
    """Show ``message`` once after the next rerun."""
    st.session_state["pf_flash"] = message


def show_flash() -> None:
    message = st.session_state.pop("pf_flash", None)
    if message:
        st.success(message)

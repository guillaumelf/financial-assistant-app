"""Streamlit side of the portfolio snapshot (spinner while prices load, missing-price note)."""

from __future__ import annotations

import streamlit as st

from src.portfolio.db import PortfolioDB
from src.portfolio.snapshot import Snapshot, build_snapshot

__all__ = ["Snapshot", "load_snapshot", "warn_missing_prices"]


def load_snapshot(db: PortfolioDB) -> Snapshot:
    with st.spinner("Fetching today's prices (justETF, then Yahoo Finance)…"):
        return build_snapshot(db)


def warn_missing_prices(snap: Snapshot) -> None:
    missing = snap.missing_prices
    if not missing.empty:
        st.warning(
            "No price for "
            + ", ".join(sorted(set(missing["instrument"])))
            + ": they count as €0 (check the ISIN / ticker, or add a manual valuation)."
        )

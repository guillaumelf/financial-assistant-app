"""Enhanced Brown sleeve of the Portfolio Tracker: its instruments mapped to the Brown assets.

The sleeve follows one zone of the Enhanced Brown engine (``brown_sleeve`` in
``config/portfolio_defaults.json``): each Brown asset (S&P 500, Nasdaq-100 x2, gold, long
bonds, energy, cash) is held through one instrument of the sleeve, identified by ISIN or
ticker (e.g. the euro fund of the life-insurance contract stands in for T-bills). The money the
month's DCA gives the sleeve is then split between those instruments with the same dynamic rule
as the sleeves (:func:`src.portfolio.analytics.next_dca`): instruments below today's recommended
weight get it first; an asset to avoid this month (weight 0) gets nothing; nothing is sold.
No Streamlit here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.portfolio import analytics as an

DEFAULTS_PATH = Path(__file__).resolve().parents[2] / "config" / "portfolio_defaults.json"


@dataclass(frozen=True)
class BrownSleeveConfig:
    sleeve: str
    zone: str
    assets: dict[str, str] = field(default_factory=dict)  # Brown asset key -> ISIN or ticker


def parse_brown_sleeve_config(raw: Mapping) -> BrownSleeveConfig:
    assets = {str(k): str(v).strip().upper() for k, v in raw.get("assets", {}).items() if v}
    if not raw.get("sleeve") or not raw.get("zone") or not assets:
        raise ValueError("brown_sleeve needs a sleeve, a zone and at least one asset")
    return BrownSleeveConfig(str(raw["sleeve"]), str(raw["zone"]), assets)


def load_brown_sleeve_config(path: Path = DEFAULTS_PATH) -> BrownSleeveConfig:
    with path.open(encoding="utf-8") as fh:
        return parse_brown_sleeve_config(json.load(fh)["brown_sleeve"])


def map_instruments(
    instruments: pd.DataFrame, sleeve_id: int, assets: Mapping[str, str]
) -> dict[str, int]:
    """Brown asset key -> instrument id, among the sleeve's instruments (ISIN or ticker match;
    the same ISIN may also exist in another sleeve, e.g. gold held for the Gold sleeve)."""
    own = instruments[instruments["sleeve_id"] == sleeve_id]
    keys = {}
    for r in own.itertuples(index=False):
        for ident in (r.isin, r.ticker):
            if isinstance(ident, str) and ident:
                keys.setdefault(ident.strip().upper(), int(r.id))
    return {asset: keys[ident] for asset, ident in assets.items() if ident in keys}


def brown_dca(
    positions: pd.DataFrame,
    instruments: pd.DataFrame,
    sleeve_id: int,
    weights: Mapping[str, float],
    mapping: Mapping[str, int],
    amount: float,
    labels: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Split ``amount`` between the sleeve's instruments towards today's Brown ``weights``
    (asset key -> weight). Columns: id, name, asset, label, target (weight within the sleeve,
    renormalised over the mapped assets), value, actual, shortfall, dca. Held instruments not
    mapped to an asset get a 0 target (they count in the sleeve value, receive nothing)."""
    labels = labels or {}
    own = instruments[instruments["sleeve_id"] == sleeve_id].set_index("id")
    held = positions[positions["sleeve_id"] == sleeve_id]
    value = held.groupby("instrument_id")["value"].sum() if not held.empty else pd.Series()
    by_id = {iid: asset for asset, iid in mapping.items()}
    mapped_total = sum(max(float(weights.get(a, 0.0)), 0.0) for a in mapping)
    rows = []
    for iid, inst in own.iterrows():
        asset = by_id.get(int(iid))
        v = float(value.get(iid, 0.0)) if pd.notna(value.get(iid, 0.0)) else 0.0
        if asset is None and v <= 0.005:
            continue  # unmapped and not held: nothing to show
        w = max(float(weights.get(asset, 0.0)), 0.0) if asset else 0.0
        rows.append(
            {
                "id": int(iid),
                "name": str(inst["name"]),
                "asset": asset or "",
                "label": labels.get(asset, asset or "not in the strategy"),
                "target": w / mapped_total if mapped_total > 0 else 0.0,
                "value": v,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "name",
                "asset",
                "label",
                "target",
                "value",
                "actual",
                "shortfall",
                "dca",
            ]
        )
    df = pd.DataFrame(rows)
    total = float(df["value"].sum())
    df["actual"] = df["value"] / total if total > 0 else 0.0
    plan = an.next_dca(df, amount)
    order = ["id", "name", "asset", "label", "target", "value", "actual", "shortfall", "dca"]
    return plan[order].sort_values(["target", "value"], ascending=False, ignore_index=True)


def rebalancing_trades(plan: pd.DataFrame, with_dca: bool = True) -> pd.DataFrame:
    """Arbitrages bringing every line of the sleeve to its target weight (``plan`` =
    :func:`brown_dca` output). ``with_dca``: start from the values after this month's DCA (the
    new money already fills part of the gaps). Adds ``start`` (value before the trade),
    ``target_value`` and ``trade`` (euros: > 0 buy, < 0 sell; the trades add up to zero, so
    the sales fund the purchases). Nothing to trade when no line has a target."""
    out = plan.copy()
    out["start"] = out["value"] + (out["dca"] if with_dca else 0.0)
    total = float(out["start"].sum())
    if float(out["target"].sum()) <= 0 or total <= 0:
        out["target_value"], out["trade"] = out["start"], 0.0
        return out
    out["target_value"] = out["target"] / float(out["target"].sum()) * total
    out["trade"] = out["target_value"] - out["start"]
    return out


def missing_assets(weights: Mapping[str, float], mapping: Mapping[str, int]) -> list[str]:
    """Assets the strategy holds today (weight > 0) with no instrument in the sleeve."""
    return [a for a, w in weights.items() if w > 0 and a not in mapping]

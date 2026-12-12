"""Tools the agent can call: governed queries over synthetic operational data."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from . import config
from .retrieval import BM25Retriever, load_chunks


@lru_cache(maxsize=1)
def bed_state() -> pd.DataFrame:
    return pd.read_csv(config.STRUCTURED_DIR / "bed_state.csv")


@lru_cache(maxsize=1)
def ed_attendances() -> pd.DataFrame:
    return pd.read_csv(config.STRUCTURED_DIR / "ed_attendances.csv")


@lru_cache(maxsize=1)
def retriever() -> BM25Retriever:
    return BM25Retriever(load_chunks(config.POLICY_DIR))


def opel_level(occupancy_pct: float) -> int:
    """Map occupancy to OPEL level using the thresholds in POL-001."""
    if occupancy_pct < 85:
        return 1
    if occupancy_pct <= 92:
        return 2
    if occupancy_pct <= 97:
        return 3
    return 4


def get_ward_occupancy(ward: str, date: str) -> dict[str, Any]:
    df = bed_state()
    row = df[(df.ward.str.lower() == ward.lower()) & (df.date == date)]
    if row.empty:
        return {"error": f"No bed state for {ward} on {date}."}
    r = row.iloc[0]
    open_beds = int(r.total_beds - r.closed_beds)
    return {
        "ward": r.ward,
        "date": date,
        "total_beds": int(r.total_beds),
        "closed_beds": int(r.closed_beds),
        "occupied_beds": int(r.occupied_beds),
        "occupancy_pct": round(float(100 * r.occupied_beds / open_beds), 1),
    }


def get_trust_occupancy(date: str) -> dict[str, Any]:
    df = bed_state()
    day = df[(df.date == date) & (df.ward != "Ward 12")]  # general and acute, excl. escalation ward
    if day.empty:
        return {"error": f"No bed state for {date}."}
    open_beds = int((day.total_beds - day.closed_beds).sum())
    occupied = int(day.occupied_beds.sum())
    pct = round(100 * occupied / open_beds, 1)
    return {
        "date": date,
        "open_beds": open_beds,
        "occupied_beds": occupied,
        "occupancy_pct": pct,
        "opel_level": opel_level(pct),
    }


def get_ed_performance(start_date: str, end_date: str) -> dict[str, Any]:
    df = ed_attendances()
    period = df[(df.date >= start_date) & (df.date <= end_date)]
    if period.empty:
        return {"error": f"No ED data between {start_date} and {end_date}."}
    att = int(period.attendances.sum())
    breaches = int(period.breaches_4h.sum())
    return {
        "start_date": start_date,
        "end_date": end_date,
        "attendances": att,
        "breaches_4h": breaches,
        "within_4h_pct": round(100 * (att - breaches) / att, 1),
        "dta_waits_over_12h": int(period.dta_waits_over_12h.sum()),
    }


def search_policies(query: str) -> dict[str, Any]:
    hits = retriever().search(query, k=3)
    return {
        "results": [
            {"source": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text} for h in hits
        ]
    }


TOOLS: dict[str, Any] = {
    "get_ward_occupancy": get_ward_occupancy,
    "get_trust_occupancy": get_trust_occupancy,
    "get_ed_performance": get_ed_performance,
    "search_policies": search_policies,
}

TOOL_SPECS = [
    {
        "name": "get_ward_occupancy",
        "description": "Bed occupancy for one ward on one date from the bed state. Occupancy excludes closed beds.",
        "parameters": {
            "type": "object",
            "properties": {
                "ward": {"type": "string", "description": "Ward name, e.g. 'Ward 7'"},
                "date": {"type": "string", "description": "ISO date, YYYY-MM-DD"},
            },
            "required": ["ward", "date"],
        },
    },
    {
        "name": "get_trust_occupancy",
        "description": "General and acute occupancy for the whole trust on a date, with the OPEL level it implies.",
        "parameters": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "ISO date, YYYY-MM-DD"}},
            "required": ["date"],
        },
    },
    {
        "name": "get_ed_performance",
        "description": (
            "Emergency department attendances, four-hour breaches, % within four hours "
            "and 12-hour waits for a date range (inclusive)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "ISO date, YYYY-MM-DD"},
                "end_date": {"type": "string", "description": "ISO date, YYYY-MM-DD"},
            },
            "required": ["start_date", "end_date"],
        },
    },
    {
        "name": "search_policies",
        "description": "Search approved trust policies. Use for rules, thresholds, targets and actions.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

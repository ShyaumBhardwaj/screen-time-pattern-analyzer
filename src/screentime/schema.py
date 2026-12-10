"""Canonical event schema that every ingestion adapter normalises into.

One row = one contiguous foreground interval of one app on one device.
"""

from __future__ import annotations

import pandas as pd

EVENT_COLUMNS = ["user_id", "app", "category", "start", "end", "source"]

# Foreground intervals longer than this are almost always a missed "background"
# event (phone left unlocked, export glitch). They are clipped, not dropped.
MAX_EVENT_SECONDS = 4 * 3600


def normalize_events(df: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Coerce a frame into the canonical schema, cleaning obviously bad rows."""
    from screentime.categories import categorize

    out = df.copy()
    if source is not None:
        out["source"] = source
    if "category" not in out.columns or out["category"].isna().any():
        cats = out["app"].map(categorize)
        out["category"] = out["category"].fillna(cats) if "category" in out.columns else cats

    out["user_id"] = out["user_id"].astype(str)
    out["app"] = out["app"].astype(str)
    out["category"] = out["category"].astype(str)
    out["source"] = out["source"].astype(str)
    out["start"] = to_utc(out["start"])
    out["end"] = to_utc(out["end"])

    out = out[out["end"] > out["start"]]
    max_end = out["start"] + pd.Timedelta(seconds=MAX_EVENT_SECONDS)
    out["end"] = out["end"].where(out["end"] <= max_end, max_end)

    out = (
        out[EVENT_COLUMNS]
        .drop_duplicates(subset=["user_id", "app", "start"])
        .sort_values(["user_id", "start"])
        .reset_index(drop=True)
    )
    return out


def to_utc(values: pd.Series) -> pd.Series:
    """Parse timestamps (datetime or ISO-8601 strings) into UTC microsecond precision."""
    if not pd.api.types.is_datetime64_any_dtype(values):
        values = pd.to_datetime(values, utc=True, format="ISO8601")
    elif values.dt.tz is None:
        values = values.dt.tz_localize("UTC")
    return values.dt.tz_convert("UTC").astype("datetime64[us, UTC]")


def empty_events() -> pd.DataFrame:
    return normalize_events(
        pd.DataFrame({c: pd.Series(dtype="object") for c in EVENT_COLUMNS}), source=None
    )

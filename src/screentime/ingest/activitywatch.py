"""ActivityWatch bucket export (JSON from the web UI or ``GET /api/0/export``).

The export looks like ``{"buckets": {"<bucket id>": {"type": ..., "hostname": ...,
"events": [{"timestamp": iso8601, "duration": seconds, "data": {...}}]}}}``.

Window buckets (type ``currentwindow``) give the focused app. AFK buckets (type
``afkstatus``) say when the user was actually at the keyboard; when present, window
time is clipped to "not-afk" periods so an app left open over lunch does not count.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from screentime.schema import normalize_events


def _events_frame(bucket: dict) -> pd.DataFrame:
    rows = []
    for ev in bucket.get("events", []):
        start = pd.Timestamp(ev["timestamp"])
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        rows.append({
            "start": start,
            "end": start + pd.Timedelta(seconds=float(ev.get("duration", 0))),
            **{f"data_{k}": v for k, v in (ev.get("data") or {}).items()},
        })
    return pd.DataFrame(rows)


def _merge_intervals(df: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    merged: list[list[pd.Timestamp]] = []
    for s, e in df.sort_values("start")[["start", "end"]].itertuples(index=False):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _clip_to(windows: pd.DataFrame, active: list[tuple[pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    if not active or windows.empty:
        return windows.iloc[0:0]
    out = []
    j = 0  # windows are sorted by start, active intervals are sorted and disjoint
    for row in windows.itertuples(index=False):
        while j < len(active) and active[j][1] <= row.start:
            j += 1
        k = j
        while k < len(active) and active[k][0] < row.end:
            s, e = active[k]
            out.append({**row._asdict(), "start": max(row.start, s), "end": min(row.end, e)})
            k += 1
    return pd.DataFrame(out, columns=windows.columns)


def parse_export(payload: dict, user_id: str | None = None) -> pd.DataFrame:
    buckets = payload.get("buckets", payload)
    frames = []
    hosts = {b.get("hostname", "unknown") for b in buckets.values()}
    for host in hosts:
        host_buckets = [b for b in buckets.values() if b.get("hostname", "unknown") == host]
        window_b = [b for b in host_buckets if b.get("type") == "currentwindow"]
        afk_b = [b for b in host_buckets if b.get("type") == "afkstatus"]
        if not window_b:
            continue
        windows = pd.concat([_events_frame(b) for b in window_b], ignore_index=True)
        if windows.empty or "data_app" not in windows.columns:
            continue
        if afk_b:
            afk = pd.concat([_events_frame(b) for b in afk_b], ignore_index=True)
            if not afk.empty and "data_status" in afk.columns:
                active = _merge_intervals(afk[afk["data_status"] == "not-afk"])
                windows = _clip_to(windows.sort_values("start"), active)
        frames.append(pd.DataFrame({
            "user_id": user_id or f"aw:{host}",
            "app": windows["data_app"],
            "start": windows["start"],
            "end": windows["end"],
            "category": None,
        }))
    if not frames:
        raise ValueError("ActivityWatch export contains no window events")
    events = pd.concat(frames, ignore_index=True)
    return _merge_adjacent(normalize_events(events, source="activitywatch"))


def _merge_adjacent(events: pd.DataFrame, gap_seconds: float = 1.0) -> pd.DataFrame:
    """ActivityWatch emits a new event when the window *title* changes; merge same-app runs."""
    if events.empty:
        return events
    ev = events.sort_values(["user_id", "start"]).reset_index(drop=True)
    prev_app = ev.groupby("user_id")["app"].shift()
    prev_end = ev.groupby("user_id")["end"].shift()
    new_run = (ev["app"] != prev_app) | ((ev["start"] - prev_end).dt.total_seconds() > gap_seconds)
    run_id = new_run.cumsum()
    merged = ev.groupby(run_id).agg(
        user_id=("user_id", "first"), app=("app", "first"), category=("category", "first"),
        start=("start", "min"), end=("end", "max"), source=("source", "first"),
    )
    return merged.reset_index(drop=True)[events.columns]


def read_activitywatch_json(path: str | Path, user_id: str | None = None) -> pd.DataFrame:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_export(payload, user_id=user_id)

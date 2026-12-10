"""Pick the right adapter for a file."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from screentime.ingest.activitywatch import read_activitywatch_json
from screentime.ingest.android import REQUIRED_COLUMNS as ANDROID_COLUMNS
from screentime.ingest.android import read_android_csv
from screentime.ingest.ios import read_knowledgec
from screentime.schema import EVENT_COLUMNS, normalize_events

SUPPORTED_SUFFIXES = {".csv", ".json", ".db", ".sqlite", ".parquet"}


def detect_format(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".db", ".sqlite"}:
        return "ios_knowledgec"
    if suffix == ".parquet":
        return "canonical"
    if suffix == ".json":
        with open(path, encoding="utf-8") as fh:
            head = json.load(fh)
        if isinstance(head, dict) and ("buckets" in head or any(
                isinstance(v, dict) and "events" in v for v in head.values())):
            return "activitywatch"
        raise ValueError(f"Unrecognised JSON export: {path}")
    if suffix == ".csv":
        cols = set(pd.read_csv(path, nrows=0).columns)
        if cols >= ANDROID_COLUMNS:
            return "android_usage_events"
        if {"user_id", "app", "start", "end"} <= cols:
            return "canonical"
        raise ValueError(f"Unrecognised CSV columns in {path}: {sorted(cols)}")
    raise ValueError(f"Unsupported file type: {path}")


def read_any(path: str | Path) -> pd.DataFrame:
    fmt = detect_format(path)
    if fmt == "android_usage_events":
        return read_android_csv(path)
    if fmt == "ios_knowledgec":
        return read_knowledgec(path)
    if fmt == "activitywatch":
        return read_activitywatch_json(path)
    raw = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    if "source" not in raw.columns:
        raw["source"] = "canonical"
    if "category" not in raw.columns:
        raw["category"] = None
    return normalize_events(raw[[c for c in EVENT_COLUMNS if c in raw.columns]])

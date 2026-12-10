"""iOS / macOS Screen Time via the ``knowledgeC.db`` SQLite database.

Apple has no Screen Time export button. The data behind Screen Time lives in the
CoreDuet ``knowledgeC.db`` database (``~/Library/Application Support/Knowledge/`` on
macOS, or extracted from an iOS backup). App foreground time is stored in
``ZOBJECT`` rows whose ``ZSTREAMNAME`` is ``/app/usage`` (iOS) or ``/app/inFocus``
(macOS), with the bundle id in ``ZVALUESTRING`` and start/end times in Mac
absolute time (seconds since 2001-01-01 UTC).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from screentime.schema import normalize_events

MAC_EPOCH_OFFSET = 978_307_200  # seconds between 1970-01-01 and 2001-01-01
STREAMS = ("/app/usage", "/app/inFocus")

QUERY = """
SELECT ZVALUESTRING AS app, ZSTARTDATE AS start_mac, ZENDDATE AS end_mac, ZSTREAMNAME AS stream
FROM ZOBJECT
WHERE ZSTREAMNAME IN (?, ?) AND ZVALUESTRING IS NOT NULL
ORDER BY ZSTARTDATE
"""


def read_knowledgec(path: str | Path, user_id: str | None = None) -> pd.DataFrame:
    path = Path(path)
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        raw = pd.read_sql_query(QUERY, conn, params=STREAMS)
    events = pd.DataFrame({
        "user_id": user_id or f"ios:{path.stem}",
        "app": raw["app"],
        "start": pd.to_datetime(raw["start_mac"] + MAC_EPOCH_OFFSET, unit="s", utc=True),
        "end": pd.to_datetime(raw["end_mac"] + MAC_EPOCH_OFFSET, unit="s", utc=True),
        "category": None,
    })
    return normalize_events(events, source="ios")

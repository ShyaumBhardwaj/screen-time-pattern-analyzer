import json
import sqlite3

import pandas as pd
import pytest

from screentime.ingest.activitywatch import parse_export
from screentime.ingest.android import parse_usage_events
from screentime.ingest.detect import detect_format, read_any
from screentime.ingest.ios import MAC_EPOCH_OFFSET, read_knowledgec
from screentime.ingest.synthetic import (
    generate,
    to_activitywatch_json,
    to_android_usage_csv,
    to_knowledgec_db,
)
from screentime.schema import EVENT_COLUMNS

T0 = 1_790_000_000_000  # epoch ms


def test_android_pairs_resume_and_pause():
    raw = pd.DataFrame({
        "timestamp": [T0, T0 + 30_000, T0 + 31_000, T0 + 90_000],
        "package_name": ["com.whatsapp", "com.whatsapp", "com.instagram.android", "com.instagram.android"],
        "event_type": [1, 2, "ACTIVITY_RESUMED", "MOVE_TO_BACKGROUND"],
    })
    ev = parse_usage_events(raw, user_id="me")
    assert list(ev.columns) == EVENT_COLUMNS
    assert list(ev["app"]) == ["com.whatsapp", "com.instagram.android"]
    assert list((ev["end"] - ev["start"]).dt.total_seconds()) == [30.0, 59.0]
    assert list(ev["category"]) == ["communication", "social"]


def test_android_new_app_and_screen_off_close_open_app():
    raw = pd.DataFrame({
        "timestamp": [T0, T0 + 10_000, T0 + 20_000, T0 + 25_000],
        # second app resumes without the first pausing; then the screen turns off
        "package_name": ["com.whatsapp", "com.reddit.frontpage", "android", "com.reddit.frontpage"],
        "event_type": [1, 1, 16, 2],
    })
    ev = parse_usage_events(raw, user_id="me")
    assert list((ev["end"] - ev["start"]).dt.total_seconds()) == [10.0, 10.0]


def test_android_launcher_ends_session_and_unclosed_app_is_dropped():
    raw = pd.DataFrame({
        "timestamp": [T0, T0 + 5_000, T0 + 9_000],
        "package_name": ["com.whatsapp", "com.android.launcher3", "com.netflix.mediaclient"],
        "event_type": [1, 1, 1],
    })
    ev = parse_usage_events(raw, user_id="me")
    assert list(ev["app"]) == ["com.whatsapp"]


def test_knowledgec_reads_app_usage_stream(tmp_path):
    db = tmp_path / "knowledgeC.db"
    start = pd.Timestamp("2026-10-01 09:00", tz="UTC").timestamp() - MAC_EPOCH_OFFSET
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE ZOBJECT (Z_PK INTEGER PRIMARY KEY, ZSTREAMNAME TEXT, "
                     "ZVALUESTRING TEXT, ZSTARTDATE REAL, ZENDDATE REAL)")
        conn.executemany("INSERT INTO ZOBJECT (ZSTREAMNAME, ZVALUESTRING, ZSTARTDATE, ZENDDATE) "
                         "VALUES (?, ?, ?, ?)", [
                             ("/app/usage", "com.burbn.instagram", start, start + 120),
                             ("/device/isLocked", None, start, start + 10),
                             ("/app/inFocus", "com.apple.mobilenotes", start + 200, start + 260),
                         ])
    ev = read_knowledgec(db)
    assert list(ev["app"]) == ["com.burbn.instagram", "com.apple.mobilenotes"]
    assert ev["start"].iloc[0] == pd.Timestamp("2026-10-01 09:00", tz="UTC")
    assert list(ev["category"]) == ["social", "productivity"]
    assert (ev["source"] == "ios").all()


def test_activitywatch_clips_to_not_afk_and_merges_title_changes():
    payload = {"buckets": {
        "aw-watcher-window_host": {"type": "currentwindow", "hostname": "host", "events": [
            {"timestamp": "2026-10-01T09:00:00+00:00", "duration": 60, "data": {"app": "Code", "title": "a.py"}},
            {"timestamp": "2026-10-01T09:01:00+00:00", "duration": 60, "data": {"app": "Code", "title": "b.py"}},
            {"timestamp": "2026-10-01T09:02:00+00:00", "duration": 600, "data": {"app": "Slack", "title": "x"}},
        ]},
        "aw-watcher-afk_host": {"type": "afkstatus", "hostname": "host", "events": [
            {"timestamp": "2026-10-01T09:00:00+00:00", "duration": 300, "data": {"status": "not-afk"}},
            {"timestamp": "2026-10-01T09:05:00+00:00", "duration": 900, "data": {"status": "afk"}},
        ]},
    }}
    ev = parse_export(payload)
    assert list(ev["app"]) == ["Code", "Slack"]
    durations = list((ev["end"] - ev["start"]).dt.total_seconds())
    assert durations == [120.0, 180.0]  # Slack clipped at the start of the afk period
    assert ev["user_id"].iloc[0] == "aw:host"


@pytest.mark.parametrize("writer,fmt", [
    (to_android_usage_csv, "android_usage_events"),
    (to_activitywatch_json, "activitywatch"),
    (to_knowledgec_db, "ios_knowledgec"),
])
def test_synthetic_round_trips_through_real_formats(tmp_path, writer, fmt):
    ev = generate(n_users=1, days=2, seed=3)
    suffix = {"android_usage_events": ".csv", "activitywatch": ".json", "ios_knowledgec": ".db"}[fmt]
    path = writer(ev, tmp_path / f"export{suffix}")
    assert detect_format(path) == fmt
    back = read_any(path)
    # Android timestamps are millisecond precision, so allow tiny differences.
    total_in = (ev["end"] - ev["start"]).dt.total_seconds().sum()
    total_out = (back["end"] - back["start"]).dt.total_seconds().sum()
    assert total_out == pytest.approx(total_in, rel=0.01)


def test_detect_rejects_unknown_json(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError):
        detect_format(p)

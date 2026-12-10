"""Synthetic usage data with a known behavioural structure, so the project runs out of the box.

Each simulated person moves between hidden attention states:

* ``focused``     long productivity sessions, few switches, phone mostly down
* ``drifting``    short sessions, frequent message checks, quick social peeks
* ``distracted``  social / video heavy, rapid switching or long video binges
* ``away``        no usage

``drifting`` usually (not always) leads into ``distracted``. That is the planted
"precursor" signal the model is meant to learn. State lengths depend on time of day
(post-lunch slump, late evening) and weekday vs weekend, and every person gets their
own traits, so the patterns are realistic but not identical.

Because the structure is planted, metrics measured on this data show that the
pipeline can recover a signal when one exists. They are not evidence of accuracy on
real people. Real exports go through the adapters in this package instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from screentime.schema import normalize_events

APPS: dict[str, list[str]] = {
    "productivity": ["com.google.android.apps.docs", "com.notion.id", "com.todoist",
                     "com.google.android.calendar"],
    "communication": ["com.whatsapp", "com.Slack", "com.google.android.gm",
                      "com.google.android.apps.messaging"],
    "social": ["com.instagram.android", "com.zhiliaoapp.musically", "com.reddit.frontpage",
               "com.twitter.android"],
    "video": ["com.google.android.youtube", "com.netflix.mediaclient"],
    "games": ["com.supercell.clashroyale"],
    "news": ["flipboard.app"],
    "browser": ["com.android.chrome"],
}

# Category mix, mean session seconds and mean idle gap seconds for each state.
STATE_PROFILE = {
    "focused": dict(mix={"productivity": 0.72, "communication": 0.12, "browser": 0.16},
                    session=300, gap=420),
    "drifting": dict(mix={"communication": 0.42, "social": 0.22, "productivity": 0.18,
                          "news": 0.08, "browser": 0.10}, session=55, gap=45),
    "distracted": dict(mix={"social": 0.48, "video": 0.30, "games": 0.10,
                            "communication": 0.12}, session=95, gap=10),
}
# Video sessions in the distracted state are binge-length.
VIDEO_SESSION_MEAN = 540


@dataclass(frozen=True)
class Persona:
    user_id: str
    wake_hour: float
    sleep_hour: float
    focus_stamina: float  # multiplies focused-state length
    drift_to_distract: float  # P(drifting -> distracted)
    weekend_looseness: float  # extra distraction on weekends


def _personas(n_users: int, rng: np.random.Generator) -> list[Persona]:
    return [
        Persona(
            user_id=f"user_{i + 1:02d}",
            wake_hour=float(rng.normal(7.3, 0.6)),
            sleep_hour=float(np.clip(rng.normal(23.4, 0.6), 21.5, 25.0)),
            focus_stamina=float(rng.uniform(0.7, 1.4)),
            drift_to_distract=float(rng.uniform(0.6, 0.85)),
            weekend_looseness=float(rng.uniform(1.1, 1.6)),
        )
        for i in range(n_users)
    ]


def _focus_mean_minutes(hour: float, weekend: bool, p: Persona) -> float:
    base = 48.0 * p.focus_stamina
    if 13.5 <= hour < 16.0:  # post-lunch slump
        base *= 0.55
    if hour >= 21.0:  # evening
        base *= 0.5
    if 9.0 <= hour < 12.0:  # morning peak
        base *= 1.3
    if weekend:
        base /= p.weekend_looseness
    return max(base, 6.0)


def _next_state(state: str, hour: float, weekend: bool, p: Persona, rng) -> str:
    if state == "focused":
        return "drifting" if rng.random() < 0.65 else "away"
    if state == "drifting":
        return "distracted" if rng.random() < p.drift_to_distract else "focused"
    if state == "distracted":
        return "away" if rng.random() < 0.55 else "focused"
    # away
    late = hour >= 21.0 or weekend
    return "drifting" if rng.random() < (0.35 if late else 0.18) else "focused"


def _state_minutes(state: str, hour: float, weekend: bool, p: Persona, rng) -> float:
    if state == "focused":
        return rng.exponential(_focus_mean_minutes(hour, weekend, p))
    if state == "drifting":
        return rng.uniform(12, 35)
    if state == "distracted":
        return rng.exponential(18 * (p.weekend_looseness if weekend else 1.0)) + 8
    return rng.exponential(35) + 5


def _sessions_for_state(state, t0, t1, rng, user_id) -> list[dict]:
    prof = STATE_PROFILE[state]
    cats = list(prof["mix"])
    probs = np.array(list(prof["mix"].values()))
    probs = probs / probs.sum()
    out = []
    t = t0 + rng.exponential(prof["gap"])
    last_app = None
    while t < t1:
        cat = cats[rng.choice(len(cats), p=probs)]
        app = APPS[cat][rng.integers(len(APPS[cat]))]
        if app == last_app:  # same app twice in a row would just be one longer session
            t += rng.exponential(prof["gap"])
            continue
        mean = VIDEO_SESSION_MEAN if cat == "video" else prof["session"]
        dur = max(3.0, rng.gamma(1.5, mean / 1.5))
        end = min(t + dur, t1)
        out.append({"user_id": user_id, "app": app, "category": cat,
                    "start_s": t, "end_s": end, "state": state})
        last_app = app
        # In the distracted state people often hop straight to the next app.
        t = end + rng.exponential(prof["gap"])
    return out


def generate(n_users: int = 4, days: int = 45, start: str = "2026-09-01",
             seed: int = 7, return_states: bool = False):
    """Generate canonical events (UTC) for ``n_users`` over ``days`` days."""
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp(start, tz="UTC")
    rows: list[dict] = []
    states: list[dict] = []
    for p in _personas(n_users, rng):
        for d in range(days):
            day0 = d * 86400.0
            weekday = (origin + pd.Timedelta(days=d)).dayofweek
            weekend = weekday >= 5
            wake = (p.wake_hour + (1.2 if weekend else 0.0) + rng.normal(0, 0.4)) * 3600
            sleep = (p.sleep_hour + (0.6 if weekend else 0.0) + rng.normal(0, 0.4)) * 3600
            t = wake
            state = "focused" if rng.random() < 0.6 else "away"
            while t < sleep:
                hour = (t / 3600.0) % 24
                length = _state_minutes(state, hour, weekend, p, rng) * 60.0
                t_end = min(t + length, sleep)
                states.append({"user_id": p.user_id, "state": state,
                               "start_s": day0 + t, "end_s": day0 + t_end})
                if state != "away":
                    for s in _sessions_for_state(state, t, t_end, rng, p.user_id):
                        s["start_s"] += day0
                        s["end_s"] += day0
                        rows.append(s)
                t = t_end
                state = _next_state(state, hour, weekend, p, rng)

    ev = pd.DataFrame(rows)
    ev["start"] = origin + pd.to_timedelta(ev["start_s"].round(3), unit="s")
    ev["end"] = origin + pd.to_timedelta(ev["end_s"].round(3), unit="s")
    events = normalize_events(ev[["user_id", "app", "category", "start", "end"]], source="synthetic")
    if not return_states:
        return events
    st = pd.DataFrame(states)
    st["start"] = origin + pd.to_timedelta(st["start_s"], unit="s")
    st["end"] = origin + pd.to_timedelta(st["end_s"], unit="s")
    return events, st[["user_id", "state", "start", "end"]]


# --- Writers that emit synthetic data in real export formats --------------------------

def to_android_usage_csv(events: pd.DataFrame, path: str | Path) -> Path:
    """Write events as an Android UsageEvents stream (resume/pause + screen on/off)."""
    ms = lambda s: (s.astype("int64") // 1000).astype("int64")  # noqa: E731  (us -> ms)
    rows = pd.concat([
        pd.DataFrame({"timestamp": ms(events["start"]), "package_name": events["app"],
                      "event_type": 1, "user_id": events["user_id"]}),
        pd.DataFrame({"timestamp": ms(events["end"]), "package_name": events["app"],
                      "event_type": 2, "user_id": events["user_id"]}),
    ]).sort_values(["user_id", "timestamp", "event_type"], ascending=[True, True, False])
    path = Path(path)
    rows.to_csv(path, index=False)
    return path


def to_activitywatch_json(events: pd.DataFrame, path: str | Path, hostname: str = "laptop") -> Path:
    """Write one user's events as an ActivityWatch export with window + afk buckets."""
    ev = events.sort_values("start")
    window_events = [
        {"timestamp": s.isoformat(), "duration": (e - s).total_seconds(),
         "data": {"app": a, "title": a}}
        for a, s, e in zip(ev["app"], ev["start"], ev["end"], strict=True)
    ]
    afk_events = [
        {"timestamp": s.isoformat(), "duration": (e - s).total_seconds(),
         "data": {"status": "not-afk"}}
        for s, e in zip(ev["start"], ev["end"], strict=True)
    ]
    payload = {"buckets": {
        f"aw-watcher-window_{hostname}": {"id": f"aw-watcher-window_{hostname}",
                                          "type": "currentwindow", "hostname": hostname,
                                          "events": window_events},
        f"aw-watcher-afk_{hostname}": {"id": f"aw-watcher-afk_{hostname}",
                                       "type": "afkstatus", "hostname": hostname,
                                       "events": afk_events},
    }}
    path = Path(path)
    path.write_text(json.dumps(payload))
    return path


def to_knowledgec_db(events: pd.DataFrame, path: str | Path) -> Path:
    """Write events into a minimal knowledgeC.db (ZOBJECT table, /app/usage stream)."""
    import sqlite3

    from screentime.ingest.ios import MAC_EPOCH_OFFSET

    path = Path(path)
    if path.exists():
        path.unlink()
    to_mac = lambda s: s.astype("int64") / 1e6 - MAC_EPOCH_OFFSET  # noqa: E731  (us -> mac secs)
    rows = list(zip(["/app/usage"] * len(events), events["app"], to_mac(events["start"]),
                    to_mac(events["end"]), strict=True))
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE ZOBJECT (Z_PK INTEGER PRIMARY KEY, ZSTREAMNAME VARCHAR, "
                     "ZVALUESTRING VARCHAR, ZSTARTDATE TIMESTAMP, ZENDDATE TIMESTAMP)")
        conn.executemany("INSERT INTO ZOBJECT (ZSTREAMNAME, ZVALUESTRING, ZSTARTDATE, ZENDDATE) "
                         "VALUES (?, ?, ?, ?)", rows)
    return path


def write_demo_exports(events: pd.DataFrame, out_dir: str | Path, fmt: str = "mixed") -> list[Path]:
    """Write synthetic events into ``out_dir`` as real export formats.

    ``mixed`` rotates users through Android CSV, ActivityWatch JSON, iOS knowledgeC.db and
    the canonical CSV so a demo run exercises every ingestion adapter.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    writers = {
        "android": lambda e, u: to_android_usage_csv(e.drop(columns="user_id").assign(user_id=f"android:{u}"),
                                                     out / f"{u}_usage_events.csv"),
        "activitywatch": lambda e, u: to_activitywatch_json(e, out / f"{u}_aw-export.json", hostname=u),  # -> aw:<u>
        "ios": lambda e, u: to_knowledgec_db(e, out / f"{u}.db"),  # -> ios:<u>
        "canonical": lambda e, u: _write_canonical(e, out / f"{u}_events.csv"),
    }
    order = ["android", "activitywatch", "ios", "canonical"]
    paths = []
    for i, (uid, e) in enumerate(events.groupby("user_id", sort=True)):
        kind = order[i % len(order)] if fmt == "mixed" else fmt
        paths.append(writers[kind](e, uid))
    return paths


def _write_canonical(events: pd.DataFrame, path: Path) -> Path:
    events.to_csv(path, index=False)
    return path

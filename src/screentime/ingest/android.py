"""Android usage events (UsageStatsManager) export.

Android does not offer a one-click Digital Wellbeing export, but the underlying
``UsageStatsManager.queryEvents`` stream is what Digital Wellbeing is built on and
what usage-export apps and ``adb`` tooling dump. This adapter reads that stream as a
CSV with columns::

    timestamp,package_name,event_type[,user_id]

``timestamp`` is epoch milliseconds. ``event_type`` is the integer constant from
``UsageEvents.Event`` or its name. Foreground intervals are rebuilt by pairing
resume/pause events, closing the open app when another app resumes or the screen
turns off (only one app can be in the foreground on a phone).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from screentime.schema import normalize_events

# Constants from android.app.usage.UsageEvents.Event
ACTIVITY_RESUMED = 1  # a.k.a. MOVE_TO_FOREGROUND
ACTIVITY_PAUSED = 2  # a.k.a. MOVE_TO_BACKGROUND
ACTIVITY_STOPPED = 23
SCREEN_INTERACTIVE = 15
SCREEN_NON_INTERACTIVE = 16
KEYGUARD_SHOWN = 17
DEVICE_SHUTDOWN = 26

_NAMES = {
    "ACTIVITY_RESUMED": ACTIVITY_RESUMED,
    "MOVE_TO_FOREGROUND": ACTIVITY_RESUMED,
    "ACTIVITY_PAUSED": ACTIVITY_PAUSED,
    "MOVE_TO_BACKGROUND": ACTIVITY_PAUSED,
    "ACTIVITY_STOPPED": ACTIVITY_STOPPED,
    "SCREEN_INTERACTIVE": SCREEN_INTERACTIVE,
    "SCREEN_NON_INTERACTIVE": SCREEN_NON_INTERACTIVE,
    "KEYGUARD_SHOWN": KEYGUARD_SHOWN,
    "DEVICE_SHUTDOWN": DEVICE_SHUTDOWN,
}
_CLOSE_ALL = {SCREEN_NON_INTERACTIVE, KEYGUARD_SHOWN, DEVICE_SHUTDOWN}
_CLOSE_APP = {ACTIVITY_PAUSED, ACTIVITY_STOPPED}

REQUIRED_COLUMNS = {"timestamp", "package_name", "event_type"}

# Packages that are the OS itself rather than an app the user chose to open.
_IGNORED_PACKAGES = {"com.android.systemui", "com.google.android.apps.nexuslauncher",
                     "com.sec.android.app.launcher", "com.android.launcher3"}


def _event_code(value) -> int:
    if isinstance(value, str) and not value.strip().lstrip("-").isdigit():
        return _NAMES.get(value.strip().upper(), -1)
    return int(value)


def parse_usage_events(raw: pd.DataFrame, user_id: str = "android") -> pd.DataFrame:
    df = raw.copy()
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Android usage CSV is missing columns: {sorted(missing)}")
    if "user_id" not in df.columns:
        df["user_id"] = user_id
    df["code"] = df["event_type"].map(_event_code)
    df["ts"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    df = df.sort_values(["user_id", "ts"], kind="stable")

    rows: list[dict] = []
    for uid, group in df.groupby("user_id", sort=False):
        current_app: str | None = None
        current_start = None
        for ts, pkg, code in zip(group["ts"], group["package_name"], group["code"], strict=True):
            if code == ACTIVITY_RESUMED:
                if pkg in _IGNORED_PACKAGES:
                    # Going to the launcher ends whatever app was open.
                    if current_app is not None:
                        rows.append({"user_id": uid, "app": current_app, "start": current_start, "end": ts})
                    current_app = None
                    continue
                if current_app == pkg:
                    continue  # a second activity of the same app
                if current_app is not None:
                    rows.append({"user_id": uid, "app": current_app, "start": current_start, "end": ts})
                current_app, current_start = pkg, ts
            elif (code in _CLOSE_APP and pkg == current_app) or (code in _CLOSE_ALL and current_app is not None):
                rows.append({"user_id": uid, "app": current_app, "start": current_start, "end": ts})
                current_app = None
        # An app still open at the end of the export has no known end: drop it.

    events = pd.DataFrame(rows, columns=["user_id", "app", "start", "end"])
    events["category"] = None
    return normalize_events(events, source="android")


def read_android_csv(path: str | Path, user_id: str | None = None) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_csv(path)
    return parse_usage_events(raw, user_id=user_id or f"android:{path.stem}")

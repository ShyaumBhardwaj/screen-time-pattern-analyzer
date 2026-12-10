"""Turn raw foreground intervals into app sessions and device pickups."""

from __future__ import annotations

import pandas as pd

# Two intervals of the same app separated by less than this are one session
# (exports often split a session when the screen rotates or a dialog opens).
MERGE_GAP_S = 5.0
# A new "pickup" starts when the device was unused for at least this long.
PICKUP_GAP_S = 120.0


def sessionize(events: pd.DataFrame) -> pd.DataFrame:
    """Return one row per app session with switch / pickup annotations.

    Added columns:
      duration_s   session length in seconds
      pickup_id    running id of the device pickup the session belongs to
      is_pickup    True for the first session of a pickup
      is_switch    True when the session follows a *different* app within the same pickup
    """
    if events.empty:
        cols = list(events.columns) + ["duration_s", "pickup_id", "is_pickup", "is_switch"]
        return pd.DataFrame(columns=cols)
    ev = events.sort_values(["user_id", "start"]).reset_index(drop=True)

    # 1) merge same-app fragments
    g = ev.groupby("user_id", sort=False)
    gap = (ev["start"] - g["end"].shift()).dt.total_seconds()
    new_session = (ev["app"] != g["app"].shift()) | (gap > MERGE_GAP_S) | gap.isna()
    sid = new_session.cumsum()
    s = ev.groupby(sid, sort=False).agg(
        user_id=("user_id", "first"), app=("app", "first"), category=("category", "first"),
        start=("start", "first"), end=("end", "max"), source=("source", "first"),
    ).reset_index(drop=True)

    # 2) pickups and switches
    g = s.groupby("user_id", sort=False)
    gap = (s["start"] - g["end"].shift()).dt.total_seconds()
    s["is_pickup"] = gap.isna() | (gap >= PICKUP_GAP_S)
    s["pickup_id"] = s["is_pickup"].cumsum()
    s["is_switch"] = ~s["is_pickup"] & (s["app"] != g["app"].shift())
    s["duration_s"] = (s["end"] - s["start"]).dt.total_seconds()
    return s

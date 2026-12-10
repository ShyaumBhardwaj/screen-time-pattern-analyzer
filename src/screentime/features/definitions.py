"""Behavioural feature definitions.

Two feature views, both keyed by ``(user_id, window_end)``:

``window_stats``      what happened inside one 15-minute window ``[window_end - 15m, window_end)``
``rolling_context``   trends over the preceding 1h / 3h, time-of-day, and the person's
                      own baseline, built only from windows that ended at or before
                      ``window_end`` (no look-ahead)

Every function here is pure (DataFrame in, DataFrame out), so the exact same code
runs during batch materialisation for training and during scheduled scoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from screentime.categories import CATEGORIES, DISTRACTING
from screentime.sessions import sessionize

SHORT_SESSION_S = 30.0
# A window counts as "low-focus" when the person was actually on a device for a while
# and the usage was either fragmented (constant switching) or dominated by
# distracting categories. This is the outcome the model forecasts.
LOW_FOCUS_MIN_ACTIVE = 5.0
LOW_FOCUS_SWITCH_RATE = 1.5  # app switches per active minute
LOW_FOCUS_DISTRACTING_SHARE = 0.5

WINDOW_STATS_FEATURES = [
    "active_min", "n_sessions", "mean_session_s", "median_session_s", "short_session_frac",
    "n_switches", "switch_rate", "n_pickups", "distinct_apps", "distracting_share",
    *[f"share_{c}" for c in CATEGORIES], "low_focus",
]


def _bin_floor(ts: pd.Series, bin_minutes: int) -> pd.Series:
    return ts.dt.floor(f"{bin_minutes}min")


def _split_across_bins(sessions: pd.DataFrame, bin_minutes: int) -> pd.DataFrame:
    """Explode sessions that cross a window boundary so time is attributed correctly."""
    width = pd.Timedelta(minutes=bin_minutes)
    first = _bin_floor(sessions["start"], bin_minutes)
    last = _bin_floor(sessions["end"] - pd.Timedelta(microseconds=1), bin_minutes)
    n = ((last - first) // width).astype("int64") + 1
    idx = np.repeat(sessions.index.to_numpy(), n.to_numpy())
    out = sessions.loc[idx].copy()
    offset = out.groupby(level=0).cumcount().to_numpy()
    out["bin_start"] = (first.loc[idx].reset_index(drop=True)
                        + pd.to_timedelta(offset * bin_minutes, unit="m")).to_numpy()
    out["seg_start"] = out[["start", "bin_start"]].max(axis=1)
    out["seg_end"] = pd.concat([out["end"], out["bin_start"] + width], axis=1).min(axis=1)
    out["seg_s"] = (out["seg_end"] - out["seg_start"]).dt.total_seconds()
    out["starts_here"] = offset == 0
    return out.reset_index(drop=True)


def compute_window_stats(events: pd.DataFrame, bin_minutes: int = 15,
                         start: pd.Timestamp | None = None,
                         end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per-user, per-window behavioural statistics on a dense time grid.

    Windows with no usage are kept (with zeros): idle time is information.
    """
    cols = ["user_id", "window_end", *WINDOW_STATS_FEATURES]
    if events.empty:
        return pd.DataFrame(columns=cols)
    sess = sessionize(events)
    seg = _split_across_bins(sess, bin_minutes)
    width = pd.Timedelta(minutes=bin_minutes)

    key = ["user_id", "bin_start"]
    starts = seg[seg["starts_here"]]
    agg = seg.groupby(key).agg(active_s=("seg_s", "sum"),
                               distinct_apps=("app", "nunique"))
    agg = agg.join(starts.groupby(key).agg(
        n_sessions=("app", "size"),
        mean_session_s=("duration_s", "mean"),
        median_session_s=("duration_s", "median"),
        short_session_frac=("duration_s", lambda d: float((d < SHORT_SESSION_S).mean())),
        n_switches=("is_switch", "sum"),
        n_pickups=("is_pickup", "sum"),
    ))
    by_cat = seg.pivot_table(index=key, columns="category", values="seg_s",
                             aggfunc="sum", fill_value=0.0)
    for c in CATEGORIES:
        if c not in by_cat.columns:
            by_cat[c] = 0.0
    # Unknown categories fold into "other".
    extra = [c for c in by_cat.columns if c not in CATEGORIES]
    if extra:
        by_cat["other"] = by_cat["other"] + by_cat[extra].sum(axis=1)
    agg = agg.join(by_cat[CATEGORIES])

    # Dense grid per user so idle windows exist.
    frames = []
    for uid, part in agg.groupby(level="user_id"):
        b = part.index.get_level_values("bin_start")
        lo = (start - width) if start is not None else b.min().normalize()
        hi = (end - width) if end is not None else b.max().normalize() + pd.Timedelta(days=1) - width
        grid = pd.date_range(lo.floor(width), hi.floor(width), freq=width, name="bin_start")
        frames.append(part.droplevel("user_id").reindex(grid).assign(user_id=uid))
    w = pd.concat(frames).reset_index()

    active_s = w["active_s"].fillna(0.0)
    w["active_min"] = active_s / 60.0
    for c in ["n_sessions", "n_switches", "n_pickups", "distinct_apps"]:
        w[c] = w[c].fillna(0).astype("int64")
    for c in ["mean_session_s", "median_session_s", "short_session_frac"]:
        w[c] = w[c].fillna(0.0)
    safe_active = active_s.where(active_s > 0, np.nan)
    for c in CATEGORIES:
        w[f"share_{c}"] = (w[c] / safe_active).fillna(0.0).clip(0, 1)
    w["distracting_share"] = sum(w[f"share_{c}"] for c in DISTRACTING).clip(0, 1)
    w["switch_rate"] = (w["n_switches"] / w["active_min"].where(w["active_min"] > 0)).fillna(0.0)
    w["low_focus"] = (
        (w["active_min"] >= LOW_FOCUS_MIN_ACTIVE)
        & ((w["switch_rate"] >= LOW_FOCUS_SWITCH_RATE)
           | (w["distracting_share"] >= LOW_FOCUS_DISTRACTING_SHARE))
    ).astype("int64")
    w["window_end"] = w["bin_start"] + width
    w = w[cols]
    if start is not None:
        w = w[w["window_end"] > start]
    if end is not None:
        w = w[w["window_end"] <= end]
    return w.sort_values(["user_id", "window_end"]).reset_index(drop=True)


ROLLING_WINDOWS = {"1h": 4, "3h": 12}
BASELINE_DAYS = 7

ROLLING_CONTEXT_FEATURES = [
    *[f"{name}_{w}" for w in ROLLING_WINDOWS for name in (
        "active_min", "switch_rate", "pickups", "short_session_frac",
        "share_communication", "distracting_share", "low_focus_count")],
    "switch_rate_trend", "active_min_trend", "comm_checks_trend",
    "minutes_since_low_focus", "screen_min_today",
    "switch_rate_vs_baseline", "active_min_vs_baseline",
    "hour_sin", "hour_cos", "is_weekend",
]


def _lookback_bins(bin_minutes: int) -> int:
    return BASELINE_DAYS * 24 * 60 // bin_minutes


def rolling_lookback(bin_minutes: int = 15) -> pd.Timedelta:
    """How much window_stats history rolling_context needs to be exact."""
    return pd.Timedelta(minutes=bin_minutes * (_lookback_bins(bin_minutes) + 13))


def compute_rolling_context(window_stats: pd.DataFrame, bin_minutes: int = 15,
                            timezone: str = "UTC") -> pd.DataFrame:
    """Rolling trend features. Row at T only uses windows ending at or before T."""
    cols = ["user_id", "window_end", *ROLLING_CONTEXT_FEATURES]
    if window_stats.empty:
        return pd.DataFrame(columns=cols)
    out = []
    base_n = _lookback_bins(bin_minutes)
    for uid, w in window_stats.sort_values("window_end").groupby("user_id", sort=False):
        w = w.set_index("window_end")
        r = pd.DataFrame(index=w.index)
        active = w["active_min"]
        for name, n in ROLLING_WINDOWS.items():
            act = active.rolling(n, min_periods=1).sum()
            r[f"active_min_{name}"] = act
            switches = w["n_switches"].rolling(n, min_periods=1).sum()
            r[f"switch_rate_{name}"] = (switches / act.where(act > 0)).fillna(0.0)
            r[f"pickups_{name}"] = w["n_pickups"].rolling(n, min_periods=1).sum()
            sessions = w["n_sessions"].rolling(n, min_periods=1).sum()
            short = (w["short_session_frac"] * w["n_sessions"]).rolling(n, min_periods=1).sum()
            r[f"short_session_frac_{name}"] = (short / sessions.where(sessions > 0)).fillna(0.0)
            for share in ("share_communication", "distracting_share"):
                weighted = (w[share] * active).rolling(n, min_periods=1).sum()
                r[f"{share}_{name}"] = (weighted / act.where(act > 0)).fillna(0.0)
            r[f"low_focus_count_{name}"] = w["low_focus"].rolling(n, min_periods=1).sum()

        r["switch_rate_trend"] = r["switch_rate_1h"] - r["switch_rate_3h"]
        r["active_min_trend"] = r["active_min_1h"] - r["active_min_3h"] / 3.0
        comm_1h = r["share_communication_1h"] * r["active_min_1h"]
        comm_3h = r["share_communication_3h"] * r["active_min_3h"] / 3.0
        r["comm_checks_trend"] = comm_1h - comm_3h

        # minutes since the last low-focus window (capped at 24h)
        lf_time = pd.Series(np.where(w["low_focus"] == 1, w.index, pd.NaT), index=w.index)
        lf_time = pd.to_datetime(lf_time, utc=True).ffill()
        since = (w.index.to_series() - lf_time).dt.total_seconds() / 60.0
        r["minutes_since_low_focus"] = since.fillna(24 * 60).clip(upper=24 * 60)

        local = w.index.tz_convert(timezone)
        local_start = local - pd.Timedelta(minutes=bin_minutes)  # the window's own start
        day = pd.Series(local_start.date, index=w.index)
        r["screen_min_today"] = active.groupby(day.values).cumsum()

        # Personal baseline: mean over the previous 7 days, excluding the last 3h so a
        # current binge does not hide itself.
        prior = w[["switch_rate", "active_min"]].shift(12)
        base = prior.rolling(base_n, min_periods=96).mean()
        r["switch_rate_vs_baseline"] = (r["switch_rate_1h"] - base["switch_rate"]).fillna(0.0)
        r["active_min_vs_baseline"] = (r["active_min_1h"] / 4.0 - base["active_min"]).fillna(0.0)

        hour = local_start.hour + local_start.minute / 60.0
        r["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        r["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        r["is_weekend"] = (local_start.dayofweek >= 5).astype("int64")
        r["user_id"] = uid
        out.append(r.reset_index())
    res = pd.concat(out, ignore_index=True)[cols]
    return res.sort_values(["user_id", "window_end"]).reset_index(drop=True)

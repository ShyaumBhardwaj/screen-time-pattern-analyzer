"""Turn model output into something a person can act on."""

from __future__ import annotations

import pandas as pd

LABELS: dict[str, str] = {
    "switch_rate_1h": "app switching in the last hour",
    "switch_rate_3h": "app switching over the last 3 hours",
    "switch_rate": "app switching in the last 15 minutes",
    "switch_rate_trend": "switching speeding up vs. the last 3 hours",
    "switch_rate_vs_baseline": "switching vs. your usual week",
    "pickups_1h": "phone pickups in the last hour",
    "pickups_3h": "phone pickups over the last 3 hours",
    "n_pickups": "pickups in the last 15 minutes",
    "share_communication_1h": "time in messaging apps (last hour)",
    "share_communication": "time in messaging apps (last 15 minutes)",
    "comm_checks_trend": "message checking ramping up",
    "short_session_frac_1h": "share of very short (<30s) sessions",
    "short_session_frac": "very short sessions (last 15 minutes)",
    "mean_session_s": "average session length",
    "median_session_s": "typical session length",
    "distracting_share_1h": "social/video time in the last hour",
    "distracting_share_3h": "social/video time over the last 3 hours",
    "low_focus_count_3h": "low-focus windows in the last 3 hours",
    "minutes_since_low_focus": "time since your last low-focus stretch",
    "screen_min_today": "screen time so far today",
    "active_min_1h": "screen time in the last hour",
    "active_min_3h": "screen time over the last 3 hours",
    "active_min": "screen time in the last 15 minutes",
    "active_min_trend": "screen time ramping up",
    "n_sessions": "app sessions in the last 15 minutes",
    "n_switches": "app switches in the last 15 minutes",
    "distinct_apps": "different apps in the last 15 minutes",
    "pickups_trend": "pickups ramping up",
    "active_min_vs_baseline": "screen time vs. your usual week",
    "hour_sin": "time of day",
    "hour_cos": "time of day",
}

SUGGESTIONS: dict[str, str] = {
    "share_communication_1h": "Batch messages: mute chat notifications for the next 45 minutes.",
    "comm_checks_trend": "Batch messages: mute chat notifications for the next 45 minutes.",
    "switch_rate_1h": "Pick one task and close the other apps; set a 25-minute timer.",
    "switch_rate_trend": "Pick one task and close the other apps; set a 25-minute timer.",
    "switch_rate_vs_baseline": "You're switching more than usual: take a 5-minute break away from screens.",
    "pickups_1h": "Put the phone out of reach or face down for the next block.",
    "short_session_frac_1h": "Lots of quick checks: turn on Do Not Disturb for a focus block.",
    "distracting_share_1h": "Social/video is creeping in: set an app timer for those apps.",
    "distracting_share_3h": "Social/video has been creeping in for a while: set an app timer for those apps.",
    "active_min_1h": "Long stretch on screens: stand up and take a 5-minute break.",
    "active_min_3h": "Long stretch on screens: stand up and take a 5-minute break.",
    "n_sessions": "Lots of app hopping: close everything except the one app you need.",
    "n_switches": "Lots of app hopping: close everything except the one app you need.",
    "low_focus_count_3h": "It's been a scattered afternoon: a short walk usually resets focus.",
    "minutes_since_low_focus": "You just came out of a low-focus stretch: start small, one clear task.",
}

# Calendar / cumulative features help the model but make poor "why" explanations:
# comparing 11pm screen-time-so-far to an all-day median is always "higher".
NOT_ACTIONABLE = {"hour_sin", "hour_cos", "is_weekend", "screen_min_today"}

DEFAULT_SUGGESTION = "Plan the next 30 minutes before you pick up the phone again."


def label(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " "))


def explain_drivers(row: pd.Series, history: pd.DataFrame, card: dict, top_k: int = 3) -> list[dict]:
    """Top precursors that are unusually high/low right now vs. the person's own recent past.

    Uses the model's global importance ranking, then keeps features where this user's
    current value is furthest from their own 7-day median (robust z-score).
    """
    ranked = [p["feature"] for p in card.get("top_precursors", []) if p["importance"] > 0]
    recent = history.tail(7 * 96)
    out = []
    for f in ranked:
        if f not in row.index or f not in recent.columns or f in NOT_ACTIONABLE:
            continue
        col = pd.to_numeric(recent[f], errors="coerce").dropna()
        if col.empty:
            continue
        med = float(col.median())
        mad = float((col - med).abs().median()) or float(col.std() or 1.0)
        z = (float(row[f]) - med) / (1.4826 * mad if mad else 1.0)
        if abs(z) < 1.0:
            continue
        out.append({
            "feature": f, "label": label(f), "value": float(row[f]), "typical": med,
            "direction": "higher" if z > 0 else "lower", "z": round(z, 2),
            "suggestion": SUGGESTIONS.get(f, DEFAULT_SUGGESTION),
        })
        if len(out) >= top_k:
            break
    return out

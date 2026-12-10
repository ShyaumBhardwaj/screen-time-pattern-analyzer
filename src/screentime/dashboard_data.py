"""Data access for the dashboard, kept separate from Streamlit so it can be tested."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from screentime.config import Settings
from screentime.etl import Warehouse
from screentime.features.views import open_store
from screentime.model.metrics import notification_times
from screentime.model.predict import NoModelError, load_latest, score_online
from screentime.pipeline import read_run_log

TREND_CATEGORIES = ["productivity", "communication", "social", "video", "other"]


@dataclass
class DashboardData:
    window_stats: pd.DataFrame
    predictions: pd.DataFrame
    nudges: pd.DataFrame
    now: pd.DataFrame
    card: dict | None
    importance: pd.DataFrame
    holdout: pd.DataFrame
    runs: pd.DataFrame
    manifest: dict
    watermarks: dict


def load(settings: Settings) -> DashboardData:
    store = open_store(settings)
    stats = store.read_offline("window_stats")
    preds = (pd.read_parquet(settings.predictions_path) if settings.predictions_path.exists()
             else pd.DataFrame(columns=["user_id", "ts", "risk", "alert", "low_focus_now"]))
    card, now, importance, holdout = None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    nudges = pd.DataFrame(columns=["user_id", "ts"])
    try:
        model, card = load_latest(settings)
        now = score_online(store, model, card)
        run_dir = settings.models_dir / card["run_id"]
        importance = pd.read_csv(run_dir / "feature_importance.csv")
        holdout = pd.read_parquet(run_dir / "holdout_predictions.parquet")
        eligible = preds[preds["low_focus_now"] == 0]
        nudges = notification_times(eligible, card["threshold"])
    except NoModelError:
        pass
    wh = Warehouse(settings.warehouse_dir)
    return DashboardData(stats, preds, nudges, now, card, importance, holdout,
                         read_run_log(settings), wh.manifest(), store.watermarks())


def daily_usage(stats: pd.DataFrame, tz: str = "UTC") -> pd.DataFrame:
    """Minutes per day per category (long format), folding minor categories into 'other'."""
    if stats.empty:
        return pd.DataFrame(columns=["day", "category", "minutes"])
    s = stats.copy()
    s["day"] = (s["window_end"] - pd.Timedelta(minutes=1)).dt.tz_convert(tz).dt.date
    for c in ["browser", "games", "news"]:
        s["share_other"] = s["share_other"] + s[f"share_{c}"]
    parts = {c: (s[f"share_{c}"] * s["active_min"]).groupby(s["day"]).sum() for c in TREND_CATEGORIES}
    wide = pd.DataFrame(parts)
    wide.index.name = "day"
    return wide.reset_index().melt(id_vars="day", var_name="category", value_name="minutes")


def daily_behaviour(stats: pd.DataFrame, tz: str = "UTC") -> pd.DataFrame:
    """Per-day behavioural summary: switch rate, pickups, low-focus hours."""
    if stats.empty:
        return pd.DataFrame()
    s = stats.copy()
    s["day"] = (s["window_end"] - pd.Timedelta(minutes=1)).dt.tz_convert(tz).dt.date
    g = s.groupby("day")
    out = pd.DataFrame({
        "screen_hours": g["active_min"].sum() / 60.0,
        "switches_per_active_min": g["n_switches"].sum() / g["active_min"].sum().clip(lower=1e-9),
        "pickups": g["n_pickups"].sum(),
        # screen time spent inside low-focus windows (not the windows' wall-clock length)
        "low_focus_hours": (s["active_min"] * s["low_focus"]).groupby(s["day"]).sum() / 60.0,
        "median_session_s": g["median_session_s"].apply(lambda x: x[x > 0].median()),
    })
    return out.reset_index()


def hourly_low_focus(stats: pd.DataFrame, tz: str = "UTC") -> pd.DataFrame:
    """Share of active windows that were low-focus, by weekday and hour."""
    s = stats[stats["active_min"] > 0].copy()
    if s.empty:
        return pd.DataFrame()
    local = (s["window_end"] - pd.Timedelta(minutes=1)).dt.tz_convert(tz)
    s["weekday"] = local.dt.dayofweek
    s["hour"] = local.dt.hour
    heat = s.pivot_table(index="weekday", columns="hour", values="low_focus", aggfunc="mean")
    return heat.reindex(index=range(7), columns=range(24))


def reliability(holdout: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    h = holdout.copy()
    h["bin"] = pd.cut(h["risk"], bins=[i / bins for i in range(bins + 1)], include_lowest=True)
    r = h.groupby("bin", observed=True).agg(predicted=("risk", "mean"), observed=("target", "mean"),
                                            n=("target", "size"))
    return r.reset_index(drop=True)


def card_json(card: dict) -> str:
    return json.dumps(card, indent=2, default=str)

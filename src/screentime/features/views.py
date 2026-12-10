"""The registered feature views. Training and scoring both get features from here."""

from __future__ import annotations

from functools import partial

import pandas as pd

from screentime.config import Settings
from screentime.features.definitions import (
    ROLLING_CONTEXT_FEATURES,
    WINDOW_STATS_FEATURES,
    compute_rolling_context,
    compute_window_stats,
    rolling_lookback,
)
from screentime.features.store import FeatureStore, FeatureView


def build_views(settings: Settings) -> list[FeatureView]:
    b = settings.bin_minutes
    return [
        FeatureView(
            name="window_stats",
            version=1,
            features=WINDOW_STATS_FEATURES,
            description=f"Usage inside each {b}-minute window: session lengths, app switches, "
                        "pickups, category mix and the low-focus flag.",
            source="events",
            compute=partial(compute_window_stats, bin_minutes=b),
            # one hour of earlier events so the first session's switch/pickup flags are right
            lookback=pd.Timedelta(hours=1),
            params={"bin_minutes": b},
        ),
        FeatureView(
            name="rolling_context",
            version=1,
            features=ROLLING_CONTEXT_FEATURES,
            description="1h/3h trends, minutes since last low-focus window, time of day and "
                        "deviation from the person's own 7-day baseline.",
            source="window_stats",
            compute=partial(compute_rolling_context, bin_minutes=b, timezone=settings.timezone),
            lookback=rolling_lookback(b),
            params={"bin_minutes": b, "timezone": settings.timezone},
        ),
    ]


def open_store(settings: Settings) -> FeatureStore:
    return FeatureStore(settings.store_dir, build_views(settings))

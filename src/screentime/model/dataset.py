"""Assemble a training set from the feature store (point-in-time correct)."""

from __future__ import annotations

import pandas as pd

from screentime.features.definitions import ROLLING_CONTEXT_FEATURES, WINDOW_STATS_FEATURES
from screentime.features.store import FeatureStore
from screentime.labels import build_labels

# The low_focus flag of the window that just ended is always 0 for eligible rows
# (we forecast *onset*), so it carries no information and is left out.
FEATURE_REFS: list[str] = [
    *[f"window_stats:{f}" for f in WINDOW_STATS_FEATURES if f != "low_focus"],
    *[f"rolling_context:{f}" for f in ROLLING_CONTEXT_FEATURES],
]


def feature_names(refs: list[str] = FEATURE_REFS) -> list[str]:
    return [r.split(":", 1)[1] for r in refs]


def build_training_frame(store: FeatureStore, horizon_bins: int,
                         refs: list[str] = FEATURE_REFS) -> pd.DataFrame:
    stats = store.read_offline("window_stats")
    labels = build_labels(stats, horizon_bins=horizon_bins)
    frame = store.get_historical_features(labels, refs, ts_col="ts")
    # Rows whose features are stale/missing (e.g. a gap in the export) are dropped.
    return frame.dropna(subset=feature_names(refs)).reset_index(drop=True)

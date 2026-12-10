"""Score windows with the latest model, reading features from the feature store."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from screentime.config import Settings
from screentime.features.store import FeatureStore
from screentime.insights import explain_drivers
from screentime.model.dataset import feature_names


class NoModelError(RuntimeError):
    pass


def load_latest(settings: Settings) -> tuple[object, dict]:
    pointer = settings.models_dir / "latest.json"
    if not pointer.exists():
        raise NoModelError("no trained model yet: run `screentime train`")
    run_id = json.loads(pointer.read_text())["run_id"]
    run_dir = settings.models_dir / run_id
    card = json.loads((run_dir / "model_card.json").read_text())
    return joblib.load(run_dir / "model.joblib"), card


def load_card(run_dir: Path) -> dict:
    return json.loads((run_dir / "model_card.json").read_text())


def _risk(model, frame: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return model.predict_proba(frame[feats].astype(float))[:, 1]


def score_online(store: FeatureStore, model, card: dict,
                 user_ids: list[str] | None = None) -> pd.DataFrame:
    """Current risk per user from the online store, with plain-language drivers."""
    refs = card["feature_refs"]
    feats = feature_names(refs)
    online = store.get_online_features(refs, user_ids).dropna(subset=feats)
    if online.empty:
        return online.assign(risk=[], alert=[], drivers=[])
    online["risk"] = _risk(model, online, feats)
    online["alert"] = online["risk"] >= card["threshold"]
    history = store.read_offline("rolling_context", user_ids=list(online["user_id"]))
    online["drivers"] = [
        explain_drivers(row, history[history["user_id"] == row["user_id"]], card)
        for _, row in online.iterrows()
    ]
    return online


def score_history(store: FeatureStore, model, card: dict,
                  since: dict[str, pd.Timestamp] | None = None) -> pd.DataFrame:
    """Risk for every materialised window after ``since[user]`` (used by the scheduled job)."""
    refs = card["feature_refs"]
    feats = feature_names(refs)
    windows = store.read_offline("window_stats")[["user_id", "window_end", "low_focus"]]
    if since:
        cutoff = windows["user_id"].map(since)
        windows = windows[cutoff.isna() | (windows["window_end"] > cutoff)]
    if windows.empty:
        return pd.DataFrame(columns=["user_id", "ts", "risk", "alert", "low_focus_now", "run_id"])
    entity = windows.rename(columns={"window_end": "ts", "low_focus": "low_focus_now"})
    frame = store.get_historical_features(entity, refs).dropna(subset=feats)
    frame["risk"] = _risk(model, frame, feats)
    frame["alert"] = (frame["risk"] >= card["threshold"]) & (frame["low_focus_now"] == 0)
    frame["run_id"] = card["run_id"]
    return frame[["user_id", "ts", "risk", "alert", "low_focus_now", "run_id"]]


def append_predictions(path: Path, new: pd.DataFrame) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(
            subset=["user_id", "ts"], keep="last")
    else:
        merged = new
    tmp = path.with_suffix(".tmp")
    merged.sort_values(["user_id", "ts"]).to_parquet(tmp, index=False)
    tmp.replace(path)
    return len(new)

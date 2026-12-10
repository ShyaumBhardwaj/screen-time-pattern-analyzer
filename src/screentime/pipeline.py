"""One end-to-end pipeline run: ingest -> materialise features -> (train) -> score."""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime

import pandas as pd

from screentime.config import Settings
from screentime.etl import Warehouse
from screentime.features.views import open_store
from screentime.model.predict import NoModelError, append_predictions, load_latest, score_history

log = logging.getLogger(__name__)


def last_complete_windows(wh: Warehouse, bin_minutes: int) -> dict[str, pd.Timestamp]:
    """The end of the last fully observed window per user (floor of the latest event end)."""
    ends: dict[str, pd.Timestamp] = {}
    for udir in sorted(wh.events_dir.glob("user_id=*")):
        files = sorted(udir.glob("date=*.parquet"))
        if not files:
            continue
        tail = pd.concat([pd.read_parquet(f, columns=["user_id", "end"]) for f in files[-2:]])
        uid = str(tail["user_id"].iloc[0])
        ends[uid] = tail["end"].max().floor(f"{bin_minutes}min")
    return ends


def materialize_all(settings: Settings, force: bool = False) -> dict:
    wh = Warehouse(settings.warehouse_dir)
    store = open_store(settings)
    ends = last_complete_windows(wh, settings.bin_minutes)
    users = sorted(ends)
    out = {}
    for view in ("window_stats", "rolling_context"):
        written = store.materialize(view, wh.load_events, users, end=ends, force=force)
        out[view] = int(sum(written.values()))
    return out


def run_pipeline(settings: Settings, retrain: str = "auto") -> dict:
    """``retrain``: "auto" (only if no model exists), "always" or "never"."""
    t0 = time.perf_counter()
    settings.ensure_dirs()
    summary: dict = {"started_at": datetime.now(UTC).isoformat(timespec="seconds")}

    wh = Warehouse(settings.warehouse_dir)
    report = wh.ingest_dir(settings.inbox_dir)
    summary["ingest"] = report.as_dict()

    summary["features_written"] = materialize_all(settings)
    store = open_store(settings)

    need_model = retrain == "always"
    if retrain == "auto":
        try:
            load_latest(settings)
        except NoModelError:
            need_model = True
    if need_model:
        from screentime.model.train import train

        result = train(store, settings, wh.sources())
        summary["trained_run"] = result.run_id

    try:
        model, card = load_latest(settings)
    except NoModelError:
        summary["scored"] = 0
    else:
        since = None
        path = settings.predictions_path
        if path.exists() and not need_model:
            # Re-score the late-data margin too: those windows may have been recomputed.
            last = pd.read_parquet(path, columns=["user_id", "ts"]).groupby("user_id")["ts"].max()
            since = (last - pd.Timedelta(hours=2)).to_dict()
        preds = score_history(store, model, card, since=since)
        summary["scored"] = append_predictions(path, preds) if len(preds) else 0
        summary["model_run"] = card["run_id"]

    summary["duration_s"] = round(time.perf_counter() - t0, 2)
    summary["status"] = "ok"
    log_run(settings, summary)
    return summary


def log_run(settings: Settings, summary: dict) -> None:
    path = settings.data_dir / "logs" / "pipeline_runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, default=str) + "\n")


def read_run_log(settings: Settings) -> pd.DataFrame:
    path = settings.data_dir / "logs" / "pipeline_runs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])

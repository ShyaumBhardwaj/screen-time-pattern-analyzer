import json

import numpy as np
import pandas as pd
import pytest

from screentime.cli import main
from screentime.ingest.synthetic import generate, write_demo_exports
from screentime.model.metrics import alert_threshold, notification_times
from screentime.model.predict import load_latest
from screentime.pipeline import read_run_log
from screentime.scheduler import LockedError, parse_interval, pipeline_lock, run_forever, run_once


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from screentime.config import Settings

    s = Settings(data_dir=tmp_path_factory.mktemp("d"))
    s.ensure_dirs()
    write_demo_exports(generate(n_users=3, days=24, seed=5), s.inbox_dir / "synthetic")
    summary = run_once(s, retrain="always")
    return s, summary


def test_pipeline_end_to_end(trained):
    s, summary = trained
    assert summary["status"] == "ok"
    assert summary["ingest"]["files_loaded"] == 3
    assert summary["scored"] > 1000
    preds = pd.read_parquet(s.predictions_path)
    assert preds["risk"].between(0, 1).all()


def test_model_beats_time_of_day_baseline_and_reports_provenance(trained):
    s, _ = trained
    _, card = load_latest(s)
    h = card["holdout"]
    assert h[card["model"]]["pr_auc"] > h["time_of_day_baseline"]["pr_auc"]
    assert card["data"]["synthetic_share"] == 1.0
    assert "synthetic" in card["data"]["note"]
    # time-aware split: the holdout starts after all development data
    assert card["data"]["holdout_start"] > card["data"]["start"]


def test_training_and_scoring_use_the_same_feature_refs(trained):
    s, _ = trained
    _, card = load_latest(s)
    from screentime.model.dataset import FEATURE_REFS

    assert card["feature_refs"] == FEATURE_REFS
    assert "window_stats:low_focus" not in card["feature_refs"]


def test_second_run_is_incremental(trained):
    s, _ = trained
    again = run_once(s)
    assert again["ingest"]["files_skipped"] == 3
    assert again["features_written"] == {"window_stats": 0, "rolling_context": 0}
    assert "trained_run" not in again
    assert len(read_run_log(s)) >= 2


def test_scheduler_runs_and_respects_lock(trained):
    s, _ = trained
    assert run_forever(s, every_s=0, max_runs=2) == 2
    with pipeline_lock(s.data_dir / ".pipeline.lock"), pytest.raises(LockedError):
        run_once(s)


def test_parse_interval():
    assert parse_interval("15m") == 900
    assert parse_interval("2h") == 7200
    with pytest.raises(ValueError):
        parse_interval("soon")


def test_nudges_respect_cooldown():
    t = pd.date_range("2026-10-01 09:00", periods=8, freq="15min", tz="UTC")
    preds = pd.DataFrame({"user_id": "u", "ts": t, "risk": [0.9] * 8})
    n = notification_times(preds, 0.5, cooldown=pd.Timedelta(minutes=60))
    assert list(n["ts"]) == [t[0], t[4]]


def test_alert_threshold_meets_precision_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    thr = alert_threshold(y, p, min_precision=0.7)
    assert (y[p >= thr]).mean() >= 0.7


def test_cli_status(trained, capsys):
    s, _ = trained
    main(["--data-dir", str(s.data_dir), "status"])
    out = json.loads(capsys.readouterr().out)
    assert out["files_ingested"] == 3 and out["event_sources"]["synthetic"] > 0


def test_dashboard_data_helpers(trained):
    from screentime import dashboard_data as dd

    s, _ = trained
    data = dd.load(s)
    assert not data.now.empty and data.card is not None
    assert set(dd.daily_usage(data.window_stats)["category"]) == set(dd.TREND_CATEGORIES)
    heat = dd.hourly_low_focus(data.window_stats)
    assert heat.values[~np.isnan(heat.values)].max() <= 1
    rel = dd.reliability(data.holdout)
    assert rel["n"].sum() == len(data.holdout)

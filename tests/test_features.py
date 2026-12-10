import pandas as pd
import pytest

from conftest import make_events, ts
from screentime.features.definitions import compute_rolling_context, compute_window_stats
from screentime.labels import build_labels
from screentime.sessions import sessionize


def test_sessionize_merges_fragments_and_counts_switches():
    ev = make_events([
        ("docs", "productivity", "2026-10-01 09:00:00", "2026-10-01 09:01:00"),
        ("docs", "productivity", "2026-10-01 09:01:02", "2026-10-01 09:02:00"),  # 2s gap -> same session
        ("chat", "communication", "2026-10-01 09:02:10", "2026-10-01 09:02:40"),  # switch
        ("insta", "social", "2026-10-01 09:10:00", "2026-10-01 09:11:00"),  # new pickup (>2 min gap)
    ])
    s = sessionize(ev)
    assert len(s) == 3
    assert list(s["is_pickup"]) == [True, False, True]
    assert list(s["is_switch"]) == [False, True, False]
    assert s["duration_s"].iloc[0] == 120


def test_time_is_split_across_window_boundaries():
    ev = make_events([("yt", "video", "2026-10-01 09:10:00", "2026-10-01 09:20:00")])
    w = compute_window_stats(ev, bin_minutes=15)
    w = w[w["active_min"] > 0].set_index("window_end")
    assert w.loc[ts("2026-10-01 09:15"), "active_min"] == pytest.approx(5)
    assert w.loc[ts("2026-10-01 09:30"), "active_min"] == pytest.approx(5)
    # the session is counted once, in the window it started in
    assert w["n_sessions"].sum() == 1
    assert w["share_video"].eq(1).all()


def test_dense_grid_and_low_focus_flag():
    rows = []
    t = pd.Timestamp("2026-10-01 10:00", tz="UTC")
    for i in range(30):  # 30 x 20s alternating apps -> 2 switches per active minute
        app, cat = ("insta", "social") if i % 2 else ("chat", "communication")
        rows.append((app, cat, str(t + pd.Timedelta(seconds=20 * i)), str(t + pd.Timedelta(seconds=20 * i + 20))))
    w = compute_window_stats(make_events(rows))
    assert len(w) == 96  # full day of 15-minute windows, idle ones included
    hot = w[w["window_end"] == ts("2026-10-01 10:15")].iloc[0]
    assert hot["active_min"] == pytest.approx(10)
    assert hot["switch_rate"] >= 1.5
    assert hot["low_focus"] == 1
    assert w["low_focus"].sum() == 1


def test_rolling_context_has_no_lookahead(synthetic_events):
    w = compute_window_stats(synthetic_events)
    full = compute_rolling_context(w)
    cut = w["window_end"].quantile(0.5)
    partial = compute_rolling_context(w[w["window_end"] <= cut])
    a = full[full["window_end"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, partial.reset_index(drop=True))


def test_labels_forecast_onset_only():
    end = pd.date_range("2026-10-01 09:15", periods=8, freq="15min", tz="UTC")
    w = pd.DataFrame({"user_id": "u", "window_end": end,
                      "low_focus": [0, 0, 0, 1, 1, 0, 0, 0],
                      "active_min": [5.0] * 8})
    lab = build_labels(w, horizon_bins=2).set_index("ts")["target"]
    # low-focus windows themselves are not eligible; the last 2 rows lack a full horizon
    assert list(lab.index) == list(end[[0, 1, 2, 5]])
    assert list(lab.values) == [0, 1, 1, 0]

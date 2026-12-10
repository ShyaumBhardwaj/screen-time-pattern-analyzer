import pandas as pd
import pytest

from screentime.config import Settings
from screentime.features.definitions import WINDOW_STATS_FEATURES
from screentime.features.store import FeatureDefinitionChanged, FeatureStore, FeatureView
from screentime.features.views import build_views


def _loader(events):
    def load(user_ids=None, start=None):
        ev = events[events["user_id"].isin(user_ids)] if user_ids else events
        return ev[ev["end"] > start] if start is not None else ev
    return load


def _materialize(store, events, end):
    users = sorted(events["user_id"].unique())
    ends = {u: end for u in users}
    for view in ("window_stats", "rolling_context"):
        store.materialize(view, _loader(events), users, end=ends)


def test_incremental_materialization_matches_full_recompute(tmp_path, synthetic_events):
    s = Settings(data_dir=tmp_path)
    ev = synthetic_events
    mid = pd.Timestamp("2026-09-12 13:00", tz="UTC")
    final = ev["end"].max().floor("15min")

    inc = FeatureStore(tmp_path / "inc", build_views(s))
    _materialize(inc, ev[ev["end"] <= mid], mid)
    _materialize(inc, ev, final)  # second run only computes windows after the watermark

    full = FeatureStore(tmp_path / "full", build_views(s))
    _materialize(full, ev, final)

    for view in ("window_stats", "rolling_context"):
        a, b = inc.read_offline(view), full.read_offline(view)
        assert len(a) == len(b)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_point_in_time_join_never_sees_the_future(tmp_path, synthetic_events):
    s = Settings(data_dir=tmp_path)
    store = FeatureStore(tmp_path / "fs", build_views(s))
    _materialize(store, synthetic_events, synthetic_events["end"].max().floor("15min"))
    stats = store.read_offline("window_stats")
    u = stats["user_id"].iloc[0]
    row = stats[(stats["user_id"] == u) & (stats["active_min"] > 3)].iloc[100]
    t = row["window_end"]
    q = pd.DataFrame({"user_id": [u, u, u],
                      "ts": [t, t + pd.Timedelta(minutes=7), t - pd.Timedelta(seconds=1)]})
    got = store.get_historical_features(q, ["window_stats:active_min"])
    assert got["active_min"].iloc[0] == row["active_min"]  # exact window end: included
    assert got["active_min"].iloc[1] == row["active_min"]  # mid-window: latest complete one
    assert got["active_min"].iloc[2] != row["active_min"]  # just before: previous window
    # far from any feature row -> stale -> NaN rather than a silently old value
    old = pd.DataFrame({"user_id": [u], "ts": [stats["window_end"].max() + pd.Timedelta(days=2)]})
    assert store.get_historical_features(old, ["window_stats:active_min"])["active_min"].isna().all()


def test_online_store_matches_latest_offline_row(tmp_path, synthetic_events):
    s = Settings(data_dir=tmp_path)
    store = FeatureStore(tmp_path / "fs", build_views(s))
    _materialize(store, synthetic_events, synthetic_events["end"].max().floor("15min"))
    refs = ["window_stats:switch_rate", "rolling_context:switch_rate_1h",
            "rolling_context:minutes_since_low_focus"]
    online = store.get_online_features(refs).set_index("user_id")
    for uid, r in online.iterrows():
        offline = store.get_historical_features(
            pd.DataFrame({"user_id": [uid], "ts": [r["ts"]]}), refs).iloc[0]
        for f in ["switch_rate", "switch_rate_1h", "minutes_since_low_focus"]:
            assert r[f] == pytest.approx(offline[f], rel=1e-12)


def test_changed_definition_requires_version_bump(tmp_path, synthetic_events):
    s = Settings(data_dir=tmp_path)
    views = build_views(s)
    store = FeatureStore(tmp_path / "fs", views)
    store.materialize("window_stats", _loader(synthetic_events), ["user_01"])

    def different(events, start=None, end=None):
        return pd.DataFrame()

    changed = FeatureView(**{**views[0].__dict__, "compute": different})
    store2 = FeatureStore(tmp_path / "fs", [changed, views[1]])
    with pytest.raises(FeatureDefinitionChanged):
        store2.materialize("window_stats", _loader(synthetic_events), ["user_01"])
    bumped = FeatureView(**{**changed.__dict__, "version": 2})
    FeatureStore(tmp_path / "fs", [bumped, views[1]]).materialize(
        "window_stats", _loader(synthetic_events), ["user_01"])


def test_unknown_feature_ref_is_rejected(tmp_path):
    store = FeatureStore(tmp_path / "fs", build_views(Settings(data_dir=tmp_path)))
    with pytest.raises(KeyError):
        store.get_online_features(["window_stats:nope"])
    assert "low_focus" in WINDOW_STATS_FEATURES

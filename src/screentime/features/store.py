"""A small, file-based feature store.

Why: the model is trained on historical windows and then scored by a scheduled job.
If training and scoring each computed features their own way, they would drift
apart (training/serving skew). Here features are computed once, by one registered
definition, and both sides read them from the store.

Layout under ``root``::

    registry.json                         view definitions, versions, code hashes, watermarks
    offline/<view>/v<version>/<user>.parquet   full history (training, backfills, dashboard)
    online.sqlite                         latest row per user per view (low-latency scoring)

Guarantees:

* **Point-in-time correctness.** ``get_historical_features`` does an as-of join: a label
  at time ``T`` only sees feature rows whose ``window_end <= T``.
* **Incremental materialisation.** Each view keeps a per-user watermark. A run only
  computes windows after it (plus a short ``late_data`` margin that is recomputed, for
  sessions still open at the previous export), re-reading just enough history (the
  view's ``lookback``) for rolling features to come out identical to a full recompute.
* **Definition versioning.** Each view stores a hash of its transformation code. If the
  code changes without a version bump, materialisation refuses to mix old and new rows.
* **Online/offline consistency.** The online row for a user is exactly the last offline
  row written in the same run.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ENTITY = "user_id"
TIMESTAMP = "window_end"


class FeatureDefinitionChanged(RuntimeError):
    pass


@dataclass(frozen=True)
class FeatureView:
    name: str
    version: int
    features: list[str]
    description: str
    # source is "events" (raw warehouse events) or the name of another feature view
    source: str
    compute: Callable[..., pd.DataFrame]
    lookback: pd.Timedelta
    params: dict = field(default_factory=dict)
    # Windows this close to the watermark are recomputed on every run, so a session that
    # was still open when the previous export was taken is attributed correctly later.
    late_data: pd.Timedelta = pd.Timedelta(hours=2)

    def definition_hash(self) -> str:
        fn = self.compute
        while hasattr(fn, "func"):  # functools.partial
            fn = fn.func
        payload = json.dumps({
            "code": inspect.getsource(fn),
            "features": self.features,
            "params": {k: str(v) for k, v in sorted(self.params.items())},
        })
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _safe(user_id: str) -> str:
    return user_id.replace("/", "_").replace(":", "_")


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


class FeatureStore:
    def __init__(self, root: str | Path, views: list[FeatureView]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.views = {v.name: v for v in views}
        self.registry_path = self.root / "registry.json"
        self.online_path = self.root / "online.sqlite"
        names = [f for v in views for f in v.features]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"feature names must be unique across views: {sorted(dupes)}")

    # -- registry ----------------------------------------------------------------------
    def registry(self) -> dict:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text())
        return {"views": {}}

    def _save_registry(self, reg: dict) -> None:
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, indent=2, sort_keys=True))
        tmp.replace(self.registry_path)

    def _check_definition(self, view: FeatureView, reg: dict, force: bool) -> dict:
        key = f"{view.name}:v{view.version}"
        entry = reg["views"].get(key)
        h = view.definition_hash()
        if entry and entry["definition_hash"] != h and not force:
            raise FeatureDefinitionChanged(
                f"Feature view '{view.name}' changed since v{view.version} was materialised. "
                "Bump its version (or re-materialise with force=True after deleting the old data)."
            )
        if entry is None or force:
            entry = {
                "name": view.name, "version": view.version, "features": view.features,
                "description": view.description, "source": view.source,
                "definition_hash": h, "watermarks": {} if entry is None else entry["watermarks"],
                "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            reg["views"][key] = entry
        return entry

    # -- offline store -----------------------------------------------------------------
    def _offline_dir(self, view: FeatureView) -> Path:
        return self.root / "offline" / view.name / f"v{view.version}"

    def read_offline(self, view_name: str, user_ids: list[str] | None = None,
                     start: pd.Timestamp | None = None) -> pd.DataFrame:
        view = self.views[view_name]
        d = self._offline_dir(view)
        files = sorted(d.glob("*.parquet")) if d.exists() else []
        if user_ids is not None:
            wanted = {_safe(u) for u in user_ids}
            files = [f for f in files if f.stem in wanted]
        frames = [pd.read_parquet(f) for f in files]
        if not frames:
            return pd.DataFrame(columns=[ENTITY, TIMESTAMP, *view.features])
        df = pd.concat(frames, ignore_index=True)
        if start is not None:
            df = df[df[TIMESTAMP] > start]
        return df.sort_values([ENTITY, TIMESTAMP]).reset_index(drop=True)

    def _append_offline(self, view: FeatureView, user_id: str, rows: pd.DataFrame) -> None:
        d = self._offline_dir(view)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{_safe(user_id)}.parquet"
        if path.exists():
            rows = pd.concat([pd.read_parquet(path), rows], ignore_index=True)
            rows = rows.drop_duplicates(subset=[ENTITY, TIMESTAMP], keep="last")
        tmp = path.with_suffix(".tmp")
        rows.sort_values(TIMESTAMP).to_parquet(tmp, index=False)
        tmp.replace(path)

    # -- online store ------------------------------------------------------------------
    def _online_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.online_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS online_features ("
            " view TEXT NOT NULL, user_id TEXT NOT NULL, window_end TEXT NOT NULL,"
            " payload TEXT NOT NULL, updated_at TEXT NOT NULL,"
            " PRIMARY KEY (view, user_id))"
        )
        return conn

    def _write_online(self, view: FeatureView, row: pd.Series) -> None:
        payload = json.dumps({f: _jsonable(row[f]) for f in view.features})
        with self._online_conn() as conn:
            conn.execute(
                "INSERT INTO online_features VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(view, user_id) DO UPDATE SET window_end=excluded.window_end, "
                "payload=excluded.payload, updated_at=excluded.updated_at",
                (f"{view.name}:v{view.version}", row[ENTITY], row[TIMESTAMP].isoformat(), payload,
                 datetime.now(UTC).isoformat(timespec="seconds")),
            )

    # -- materialisation ---------------------------------------------------------------
    def materialize(self, view_name: str, load_events: Callable[..., pd.DataFrame],
                    users: list[str], end: dict[str, pd.Timestamp] | None = None,
                    force: bool = False) -> dict[str, int]:
        """Compute and store new rows for ``view_name``. Returns rows written per user.

        ``load_events(user_ids=[u], start=ts)`` supplies raw events for "events" views.
        ``end`` optionally caps the last window per user (the last *complete* window).
        """
        view = self.views[view_name]
        reg = self.registry()
        entry = self._check_definition(view, reg, force)
        written: dict[str, int] = {}
        for uid in users:
            wm_raw = entry["watermarks"].get(uid)
            wm = pd.Timestamp(wm_raw) if wm_raw else None
            if force:
                wm = None
            redo_from = wm - view.late_data if wm is not None else None
            since = redo_from - view.lookback if redo_from is not None else None
            user_end = end.get(uid) if end else None

            if view.source == "events":
                src = load_events(user_ids=[uid], start=since)
                if src.empty:
                    continue
                rows = view.compute(src, start=redo_from, end=user_end)
            else:
                src = self.read_offline(view.source, user_ids=[uid], start=since)
                if src.empty:
                    continue
                if user_end is not None:
                    src = src[src[TIMESTAMP] <= user_end]
                rows = view.compute(src)
            if redo_from is not None:
                rows = rows[rows[TIMESTAMP] > redo_from]
            if rows.empty:
                continue
            rows = rows[[ENTITY, TIMESTAMP, *view.features]].reset_index(drop=True)
            new_rows = int((rows[TIMESTAMP] > wm).sum()) if wm is not None else len(rows)
            self._append_offline(view, uid, rows)  # upsert: recomputed rows replace old ones
            last = rows.iloc[-1]
            self._write_online(view, last)
            entry["watermarks"][uid] = max(last[TIMESTAMP], wm).isoformat() if wm is not None \
                else last[TIMESTAMP].isoformat()
            entry["last_materialized_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            written[uid] = new_rows
        self._save_registry(reg)
        return written

    # -- retrieval ---------------------------------------------------------------------
    def _resolve(self, refs: list[str]) -> dict[str, list[str]]:
        by_view: dict[str, list[str]] = {}
        for ref in refs:
            view_name, feat = ref.split(":", 1)
            if view_name not in self.views or feat not in self.views[view_name].features:
                raise KeyError(f"unknown feature reference '{ref}'")
            by_view.setdefault(view_name, []).append(feat)
        return by_view

    def get_historical_features(self, entity_df: pd.DataFrame, refs: list[str],
                                ts_col: str = "ts") -> pd.DataFrame:
        """Point-in-time join of features onto (user_id, ts) rows.

        Each row receives, per view, the latest feature row with ``window_end <= ts`` and
        no older than one window width; otherwise the features are NaN (stale).
        """
        out = entity_df.copy()
        out[ts_col] = pd.to_datetime(out[ts_col], utc=True).astype("datetime64[us, UTC]")
        out["_order"] = np.arange(len(out))
        out = out.sort_values(ts_col)
        for view_name, feats in self._resolve(refs).items():
            view = self.views[view_name]
            users = sorted(out[ENTITY].unique())
            fv = self.read_offline(view_name, user_ids=users)[[ENTITY, TIMESTAMP, *feats]]
            fv[TIMESTAMP] = fv[TIMESTAMP].astype("datetime64[us, UTC]")
            tol = pd.Timedelta(minutes=int(view.params.get("bin_minutes", 15)))
            out = pd.merge_asof(
                out, fv.sort_values(TIMESTAMP), left_on=ts_col, right_on=TIMESTAMP,
                by=ENTITY, direction="backward", allow_exact_matches=True, tolerance=tol,
            ).drop(columns=TIMESTAMP)
        return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    def get_online_features(self, refs: list[str], user_ids: list[str] | None = None) -> pd.DataFrame:
        """Latest feature values per user, as served to the scheduled scorer."""
        by_view = self._resolve(refs)
        if not self.online_path.exists():
            return pd.DataFrame(columns=[ENTITY, "ts", *[r.split(":", 1)[1] for r in refs]])
        records: dict[str, dict] = {}
        with self._online_conn() as conn:
            for view_name, feats in by_view.items():
                view = self.views[view_name]
                rows = conn.execute(
                    "SELECT user_id, window_end, payload FROM online_features WHERE view = ?",
                    (f"{view.name}:v{view.version}",),
                ).fetchall()
                for uid, wend, payload in rows:
                    if user_ids is not None and uid not in user_ids:
                        continue
                    data = json.loads(payload)
                    rec = records.setdefault(uid, {ENTITY: uid, "ts": wend})
                    rec["ts"] = min(rec["ts"], wend)
                    rec.update({f: data.get(f) for f in feats})
        df = pd.DataFrame(list(records.values()))
        if df.empty:
            return pd.DataFrame(columns=[ENTITY, "ts", *[r.split(":", 1)[1] for r in refs]])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df.sort_values(ENTITY).reset_index(drop=True)

    def watermarks(self) -> dict[str, dict[str, str]]:
        return {k: v.get("watermarks", {}) for k, v in self.registry()["views"].items()}

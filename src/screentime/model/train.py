"""Train and evaluate the low-focus precursor model with time-aware validation.

Validation never shuffles time:

* the last ``holdout_frac`` of the timeline is a held-out test period;
* model selection uses expanding-window (walk-forward) folds on the rest;
* every split has an embargo of one forecast horizon, because a label at ``T`` looks
  ``horizon`` into the future and would otherwise leak the first validation rows.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from screentime.config import Settings
from screentime.features.store import FeatureStore
from screentime.model.baselines import TimeOfDayBaseline
from screentime.model.dataset import FEATURE_REFS, build_training_frame, feature_names
from screentime.model.metrics import alert_threshold, classification_metrics, episode_metrics

log = logging.getLogger(__name__)


def candidate_models(seed: int = 0) -> dict:
    return {
        "time_of_day_baseline": lambda: TimeOfDayBaseline(),
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000)),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed),
    }


def _fit_predict(name: str, factory, train: pd.DataFrame, test: pd.DataFrame,
                 feats: list[str]) -> tuple[object, np.ndarray]:
    model = factory()
    if name == "time_of_day_baseline":
        model.fit(train, train["target"])
        return model, model.predict_proba(test)[:, 1]
    model.fit(train[feats], train["target"])
    return model, model.predict_proba(test[feats])[:, 1]


def walk_forward_folds(ts: pd.Series, n_folds: int, embargo: pd.Timedelta):
    """Yield (train_mask, val_mask) with expanding training windows."""
    t0, t1 = ts.min(), ts.max()
    edges = [t0 + (t1 - t0) * (i / (n_folds + 1)) for i in range(1, n_folds + 2)]
    for i in range(n_folds):
        val_start, val_end = edges[i], edges[i + 1]
        train_mask = ts < (val_start - embargo)
        val_mask = (ts >= val_start) & (ts < val_end)
        if train_mask.sum() and val_mask.sum():
            yield train_mask.to_numpy(), val_mask.to_numpy()


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    card: dict


def _data_provenance(sources: dict[str, int]) -> dict:
    total = sum(sources.values()) or 1
    synthetic_share = sources.get("synthetic", 0) / total
    if synthetic_share == 1.0:
        note = ("All metrics were measured on synthetic data from screentime.ingest.synthetic. "
                "That generator plants a 'drifting -> distracted' pattern on purpose, so these "
                "numbers show the pipeline can learn such a pattern; they are not evidence of "
                "accuracy on real people.")
    elif synthetic_share > 0:
        note = (f"Metrics mix real exports and synthetic data ({synthetic_share:.0%} synthetic "
                "events). Do not read them as real-world accuracy.")
    else:
        note = "Metrics were measured on the real exports ingested into this data directory."
    return {"event_sources": sources, "synthetic_share": synthetic_share, "note": note}


def train(store: FeatureStore, settings: Settings, sources: dict[str, int],
          holdout_frac: float = 0.2, n_folds: int = 4, seed: int = 0) -> TrainResult:
    feats = feature_names(FEATURE_REFS)
    frame = build_training_frame(store, settings.horizon_bins).sort_values("ts")
    if frame["target"].nunique() < 2 or len(frame) < 500:
        raise RuntimeError(f"not enough labelled data to train ({len(frame)} rows)")
    embargo = pd.Timedelta(minutes=settings.bin_minutes * settings.horizon_bins)

    holdout_start = frame["ts"].quantile(1 - holdout_frac)
    dev = frame[frame["ts"] < holdout_start - embargo].reset_index(drop=True)
    test = frame[frame["ts"] >= holdout_start].reset_index(drop=True)

    # 1) model selection on walk-forward folds
    cv: dict[str, list[float]] = {}
    oof: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, factory in candidate_models(seed).items():
        scores, ys, ps = [], [], []
        for tr, va in walk_forward_folds(dev["ts"], n_folds, embargo):
            if dev.loc[tr, "target"].nunique() < 2 or dev.loc[va, "target"].nunique() < 2:
                continue
            _, p = _fit_predict(name, factory, dev[tr], dev[va], feats)
            scores.append(classification_metrics(dev.loc[va, "target"], p, 0.5)["pr_auc"])
            ys.append(dev.loc[va, "target"].to_numpy())
            ps.append(p)
        cv[name] = scores
        oof[name] = (np.concatenate(ys), np.concatenate(ps))
        log.info("%s walk-forward PR-AUC: %s", name, np.round(scores, 3))
    learned = [n for n in cv if n != "time_of_day_baseline"]
    chosen = max(learned, key=lambda n: np.mean(cv[n]))
    threshold = alert_threshold(*oof[chosen])

    # 2) refit on all dev data, evaluate once on the untouched holdout
    test_metrics, test_preds = {}, {}
    models = {}
    for name, factory in candidate_models(seed).items():
        model, p = _fit_predict(name, factory, dev, test, feats)
        thr = threshold if name == chosen else alert_threshold(*oof[name])
        test_metrics[name] = classification_metrics(test["target"], p, thr)
        test_preds[name] = p
        models[name] = model

    stats = store.read_offline("window_stats")
    pred_df = test[["user_id", "ts", "target"]].assign(risk=test_preds[chosen])
    episodes = episode_metrics(stats, pred_df, threshold, settings.bin_minutes, settings.horizon_bins)

    # 3) which precursors matter (permutation importance on the holdout)
    sample = test.sample(min(len(test), 6000), random_state=seed)
    imp = permutation_importance(models[chosen], sample[feats], sample["target"],
                                 scoring="average_precision", n_repeats=5, random_state=seed)
    importance = (pd.DataFrame({"feature": feats, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    # 4) final model on all labelled data, for scoring going forward
    final_model, _ = _fit_predict(chosen, candidate_models(seed)[chosen], frame, frame.iloc[:1], feats)

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = settings.models_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, run_dir / "model.joblib")
    pred_df.to_parquet(run_dir / "holdout_predictions.parquet", index=False)
    importance.to_csv(run_dir / "feature_importance.csv", index=False)

    card = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": (f"Predict at the end of each {settings.bin_minutes}-min window whether a "
                 f"low-focus window starts within the next "
                 f"{settings.bin_minutes * settings.horizon_bins} minutes."),
        "model": chosen,
        "feature_refs": FEATURE_REFS,
        "feature_views": {k: v["definition_hash"] for k, v in store.registry()["views"].items()},
        "threshold": threshold,
        "threshold_policy": "most sensitive threshold with walk-forward precision >= 0.6 "
                            "(falls back to best F1)",
        "bin_minutes": settings.bin_minutes,
        "horizon_bins": settings.horizon_bins,
        "data": {
            "rows": len(frame), "dev_rows": len(dev), "holdout_rows": len(test),
            "users": int(frame["user_id"].nunique()),
            "start": frame["ts"].min().isoformat(), "end": frame["ts"].max().isoformat(),
            "holdout_start": holdout_start.isoformat(),
            "positive_rate": float(frame["target"].mean()),
            **_data_provenance(sources),
        },
        "walk_forward_pr_auc": {k: [round(s, 4) for s in v] for k, v in cv.items()},
        "holdout": test_metrics,
        "holdout_episodes": episodes,
        "top_precursors": importance.head(10).to_dict(orient="records"),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    (run_dir / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    (settings.models_dir / "latest.json").write_text(json.dumps({"run_id": run_id}))
    return TrainResult(run_id, run_dir, card)

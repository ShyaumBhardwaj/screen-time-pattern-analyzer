"""Evaluation metrics, including ones that matter for an alerting product."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    pred = p >= threshold
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def alert_threshold(y, p, min_precision: float = 0.6, min_recall: float = 0.3) -> float:
    """Threshold for nudges: the most sensitive one whose precision is >= ``min_precision``.

    Too many false nudges train people to ignore them, so precision is the constraint and
    recall is maximised under it. Falls back to the best-F1 threshold if no threshold
    reaches the precision target with useful recall.
    """
    prec, rec, thr = precision_recall_curve(y, p)
    ok = (prec[:-1] >= min_precision) & (rec[:-1] >= min_recall)
    if ok.any():
        return float(thr[np.argmax(ok)])  # thresholds ascend, so the first is most sensitive
    return best_f1_threshold(y, p)


def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[i]) if len(thr) else 0.5


DEFAULT_COOLDOWN = pd.Timedelta(minutes=60)


def notification_times(preds: pd.DataFrame, threshold: float,
                       cooldown: pd.Timedelta = DEFAULT_COOLDOWN) -> pd.DataFrame:
    """Turn a risk series into the nudges a person would actually receive.

    A nudge fires when risk crosses the threshold, then stays quiet for ``cooldown``
    even if risk remains high. Counting nudges (not every high-risk window) is what
    keeps "alerts per day" honest.
    """
    rows = []
    for uid, p in preds.sort_values("ts").groupby("user_id", sort=False):
        last = None
        for ts, risk in zip(p["ts"], p["risk"], strict=True):
            if risk >= threshold and (last is None or ts - last >= cooldown):
                rows.append((uid, ts))
                last = ts
    return pd.DataFrame(rows, columns=["user_id", "ts"])


def episode_metrics(window_stats: pd.DataFrame, preds: pd.DataFrame, threshold: float,
                    bin_minutes: int, horizon_bins: int) -> dict:
    """How useful are nudges for real low-focus *episodes*?

    An episode starts at the first low-focus window after a non-low-focus one. It is
    "caught" if a nudge (see ``notification_times``) fired in the forecast horizon
    before it began. Lead time = episode start - that nudge.
    """
    width = pd.Timedelta(minutes=bin_minutes)
    horizon = width * horizon_bins
    nudges = notification_times(preds, threshold)
    leads, caught, total = [], 0, 0
    t_min, t_max = preds["ts"].min(), preds["ts"].max()
    for uid, w in window_stats.groupby("user_id"):
        w = w.sort_values("window_end")
        lf = w["low_focus"].astype(int)
        onset = (lf == 1) & (lf.shift(fill_value=0) == 0)
        starts = w.loc[onset, "window_end"] - width
        alerts = nudges.loc[nudges["user_id"] == uid, "ts"]
        for s in starts:
            if s - horizon < t_min or s > t_max:
                continue
            total += 1
            before = alerts[(alerts >= s - horizon) & (alerts <= s)]
            if len(before):
                caught += 1
                leads.append((s - before.min()).total_seconds() / 60.0)
    active_days = preds[["user_id"]].assign(d=preds["ts"].dt.floor("D")).drop_duplicates().shape[0]
    n_alerts = len(nudges)
    return {
        "episodes": total,
        "episodes_caught": caught,
        "episode_recall": float(caught / total) if total else float("nan"),
        "median_lead_minutes": float(np.median(leads)) if leads else float("nan"),
        "nudges": n_alerts,
        "nudge_precision": float(caught_nudges(nudges, window_stats, horizon) / n_alerts) if n_alerts else float("nan"),
        "alerts_per_user_day": float(n_alerts / active_days) if active_days else float("nan"),
    }


def caught_nudges(nudges: pd.DataFrame, window_stats: pd.DataFrame, horizon: pd.Timedelta) -> int:
    """Nudges followed by a low-focus window within the horizon."""
    hits = 0
    for uid, n in nudges.groupby("user_id"):
        w = window_stats[(window_stats["user_id"] == uid) & (window_stats["low_focus"] == 1)]
        lf_ends = w["window_end"].sort_values()
        for ts in n["ts"]:
            if ((lf_ends > ts) & (lf_ends <= ts + horizon)).any():
                hits += 1
    return hits

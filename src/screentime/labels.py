"""Training labels: does a low-focus period *start* within the forecast horizon?

The model is scored at the end of each window ``T``. A row is a positive when the
window that just ended was *not* low-focus and at least one of the next
``horizon_bins`` windows is. Predicting onset (rather than "will I still be
distracted in 15 minutes") is what makes an alert useful, and it removes the trivial
"distracted now, so distracted next" persistence signal.

Rows are only eligible when the person used a device in the last 3 hours (asleep or
away periods would be easy, uninformative negatives) and the whole horizon has been
observed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_labels(window_stats: pd.DataFrame, horizon_bins: int = 4,
                 activity_lookback_bins: int = 12) -> pd.DataFrame:
    out = []
    for uid, w in window_stats.sort_values("window_end").groupby("user_id", sort=False):
        lf = w["low_focus"].to_numpy()
        n = len(lf)
        future = np.zeros(n, dtype=bool)
        observed = np.arange(n) + horizon_bins < n
        for k in range(1, horizon_bins + 1):
            shifted = np.zeros(n, dtype=bool)
            shifted[:-k] = lf[k:] == 1
            future |= shifted
        recent_active = (w["active_min"].rolling(activity_lookback_bins, min_periods=1).sum()
                         .to_numpy() > 0)
        eligible = (lf == 0) & observed & recent_active
        out.append(pd.DataFrame({
            "user_id": uid,
            "ts": w["window_end"].to_numpy()[eligible],
            "target": future[eligible].astype("int64"),
        }))
    if not out:
        return pd.DataFrame(columns=["user_id", "ts", "target"])
    labels = pd.concat(out, ignore_index=True)
    labels["ts"] = pd.to_datetime(labels["ts"], utc=True)
    return labels

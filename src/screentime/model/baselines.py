"""Simple baselines the model has to beat."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TimeOfDayBaseline:
    """P(onset) from the person's historical rate at this hour (weekday vs weekend).

    This is the "you always lose focus around 3pm" model. Rates are shrunk toward the
    person's overall rate when an hour has few observations.
    """

    def __init__(self, prior_strength: float = 20.0):
        self.prior_strength = prior_strength

    @staticmethod
    def _keys(df: pd.DataFrame) -> pd.DataFrame:
        hour = (np.round(np.degrees(np.arctan2(df["hour_sin"], df["hour_cos"])) / 15.0) % 24)
        return pd.DataFrame({"user_id": df["user_id"].to_numpy(),
                             "hour": hour.astype(int).to_numpy(),
                             "is_weekend": df["is_weekend"].astype(int).to_numpy()})

    def fit(self, df: pd.DataFrame, y) -> TimeOfDayBaseline:
        k = self._keys(df).assign(y=np.asarray(y))
        self.global_rate_ = float(k["y"].mean())
        self.user_rate_ = k.groupby("user_id")["y"].mean().to_dict()
        g = k.groupby(["user_id", "hour", "is_weekend"])["y"].agg(["sum", "count"])
        self.table_ = g
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        k = self._keys(df)
        prior = k["user_id"].map(self.user_rate_).fillna(self.global_rate_).to_numpy()
        joined = k.join(self.table_, on=["user_id", "hour", "is_weekend"])
        s = joined["sum"].fillna(0).to_numpy()
        c = joined["count"].fillna(0).to_numpy()
        p = (s + self.prior_strength * prior) / (c + self.prior_strength)
        return np.column_stack([1 - p, p])

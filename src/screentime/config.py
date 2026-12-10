"""Runtime settings shared by the ETL job, feature store, model and dashboard."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("SCREENTIME_DATA_DIR", "data")))
    # Width of one feature window. Every feature row describes [window_end - bin, window_end).
    bin_minutes: int = 15
    # How far ahead the model looks: "will a low-focus period start in the next N bins?"
    horizon_bins: int = 4
    # Timezone used for time-of-day features. Events are always stored in UTC.
    timezone: str = field(default_factory=lambda: os.environ.get("SCREENTIME_TZ", "UTC"))

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def warehouse_dir(self) -> Path:
        return self.data_dir / "warehouse"

    @property
    def store_dir(self) -> Path:
        return self.data_dir / "feature_store"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def predictions_path(self) -> Path:
        return self.data_dir / "predictions" / "predictions.parquet"

    def ensure_dirs(self) -> None:
        for d in (self.inbox_dir, self.warehouse_dir, self.store_dir, self.models_dir,
                  self.predictions_path.parent):
            d.mkdir(parents=True, exist_ok=True)

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from screentime.config import Settings


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def make_events(rows: list[tuple], user: str = "u1", source: str = "test") -> pd.DataFrame:
    """rows: (app, category, start, end) with ISO strings."""
    return pd.DataFrame(
        [{"user_id": user, "app": a, "category": c, "start": ts(s), "end": ts(e), "source": source}
         for a, c, s, e in rows]
    ).astype({"start": "datetime64[us, UTC]", "end": "datetime64[us, UTC]"})


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(data_dir=tmp_path / "data")
    s.ensure_dirs()
    return s


@pytest.fixture(scope="session")
def synthetic_events() -> pd.DataFrame:
    from screentime.ingest.synthetic import generate

    return generate(n_users=2, days=21, seed=11)

"""ETL: raw export files -> canonical events in a partitioned Parquet warehouse.

* Idempotent: every file is fingerprinted (SHA-256) and recorded in a manifest, so a
  file dropped into the inbox twice is only loaded once.
* Deduplicating: re-exports usually overlap the previous export. Events are merged
  into ``user_id``/``date`` partitions and de-duplicated on ``(user_id, app, start)``.
* Incremental: only partitions touched by new data are rewritten, and the job reports
  which users/dates changed so downstream feature materialisation can stay cheap.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from screentime.ingest.detect import SUPPORTED_SUFFIXES, detect_format, read_any
from screentime.schema import EVENT_COLUMNS, empty_events, normalize_events

log = logging.getLogger(__name__)

# Files inside a directory with this name are tagged as synthetic.
SYNTHETIC_DIR = "synthetic"


@dataclass
class IngestReport:
    files_seen: int = 0
    files_loaded: int = 0
    files_skipped: int = 0
    files_failed: list[str] = field(default_factory=list)
    rows_read: int = 0
    rows_new: int = 0
    partitions_written: int = 0
    users_touched: set[str] = field(default_factory=set)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["users_touched"] = sorted(self.users_touched)
        return d


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe(user_id: str) -> str:
    return user_id.replace("/", "_").replace(":", "_")


class Warehouse:
    """Partitioned Parquet store of canonical events: events/user_id=<u>/date=<d>.parquet"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.events_dir = self.root / "events"
        self.manifest_path = self.root / "_manifest.json"
        self.events_dir.mkdir(parents=True, exist_ok=True)

    # -- manifest ----------------------------------------------------------------------
    def manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text())
        return {"files": {}}

    def _save_manifest(self, manifest: dict) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(self.manifest_path)

    # -- writes ------------------------------------------------------------------------
    def _partition_path(self, user_id: str, date: str) -> Path:
        return self.events_dir / f"user_id={_safe(user_id)}" / f"date={date}.parquet"

    def upsert(self, events: pd.DataFrame) -> tuple[int, int]:
        """Merge events into partitions. Returns (new_rows, partitions_written)."""
        if events.empty:
            return 0, 0
        events = events.assign(_date=events["start"].dt.strftime("%Y-%m-%d"))
        new_rows = written = 0
        for (uid, date), part in events.groupby(["user_id", "_date"], sort=True):
            path = self._partition_path(uid, date)
            part = part.drop(columns="_date")
            if path.exists():
                existing = pd.read_parquet(path)
                merged = normalize_events(pd.concat([existing, part], ignore_index=True))
                added = len(merged) - len(existing)
            else:
                merged = normalize_events(part)
                added = len(merged)
            if added == 0:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            merged.to_parquet(tmp, index=False)
            tmp.replace(path)
            new_rows += added
            written += 1
        return new_rows, written

    def ingest_files(self, paths: list[Path]) -> IngestReport:
        report = IngestReport()
        manifest = self.manifest()
        for path in sorted(paths):
            report.files_seen += 1
            digest = file_sha256(path)
            if digest in manifest["files"]:
                report.files_skipped += 1
                continue
            try:
                fmt = detect_format(path)
                events = read_any(path)
                if path.parent.name == SYNTHETIC_DIR:
                    # Generated data keeps its real export format for parsing but is tagged
                    # so model cards and the dashboard never present it as real usage.
                    events["source"] = "synthetic"
            except Exception as exc:  # one bad file must not stop the job
                log.warning("failed to ingest %s: %s", path, exc)
                report.files_failed.append(f"{path.name}: {exc}")
                continue
            new_rows, written = self.upsert(events)
            report.files_loaded += 1
            report.rows_read += len(events)
            report.rows_new += new_rows
            report.partitions_written += written
            report.users_touched.update(events["user_id"].unique())
            manifest["files"][digest] = {
                "name": path.name, "format": fmt, "rows": len(events), "new_rows": new_rows,
                "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            self._save_manifest(manifest)
            log.info("ingested %s (%s): %d rows, %d new", path.name, fmt, len(events), new_rows)
        return report

    def ingest_dir(self, inbox: str | Path) -> IngestReport:
        inbox = Path(inbox)
        files = [p for p in inbox.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]
        return self.ingest_files(files)

    # -- reads -------------------------------------------------------------------------
    def load_events(self, user_ids: list[str] | None = None, start: pd.Timestamp | None = None,
                    end: pd.Timestamp | None = None) -> pd.DataFrame:
        frames = []
        wanted = None if user_ids is None else {_safe(u) for u in user_ids}
        for udir in sorted(self.events_dir.glob("user_id=*")):
            if wanted is not None and udir.name.split("=", 1)[1] not in wanted:
                continue
            for f in sorted(udir.glob("date=*.parquet")):
                day = pd.Timestamp(f.stem.split("=", 1)[1], tz="UTC")
                if start is not None and day + pd.Timedelta(days=1) < start:
                    continue
                if end is not None and day > end:
                    continue
                frames.append(pd.read_parquet(f))
        if not frames:
            return empty_events()
        ev = pd.concat(frames, ignore_index=True)[EVENT_COLUMNS]
        if start is not None:
            ev = ev[ev["end"] > start]
        if end is not None:
            ev = ev[ev["start"] < end]
        return ev.sort_values(["user_id", "start"]).reset_index(drop=True)

    def sources(self) -> dict[str, int]:
        ev = self.load_events()
        return ev["source"].value_counts().to_dict() if not ev.empty else {}

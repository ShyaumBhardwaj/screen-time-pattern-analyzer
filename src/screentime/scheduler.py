"""Scheduled ingestion job.

``screentime schedule --every 15m`` polls the inbox on a fixed interval and runs the
pipeline. A lock file stops two schedulers (or a scheduler and a manual run) from
writing to the same data directory at once; a stale lock from a crashed process is
taken over. Failures are logged and retried on the next tick instead of killing the
loop. For cron / systemd / GitHub Actions, use ``screentime run`` instead (see README).
"""

from __future__ import annotations

import logging
import os
import re
import signal
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from screentime.config import Settings
from screentime.pipeline import log_run, run_pipeline

log = logging.getLogger(__name__)


class LockedError(RuntimeError):
    pass


def parse_interval(text: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", text)
    if not m:
        raise ValueError(f"bad interval '{text}' (use e.g. 30s, 15m, 1h)")
    value, unit = float(m.group(1)), m.group(2) or "s"
    return value * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def pipeline_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(path.read_text().strip() or 0)
        except (ValueError, OSError):
            pid = 0
        if pid and _pid_alive(pid):
            raise LockedError(f"another pipeline run holds {path} (pid {pid})") from None
        log.warning("removing stale lock from pid %s", pid)
        path.unlink(missing_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


def run_once(settings: Settings, retrain: str = "auto") -> dict:
    with pipeline_lock(settings.data_dir / ".pipeline.lock"):
        return run_pipeline(settings, retrain=retrain)


def run_forever(settings: Settings, every_s: float, max_runs: int | None = None,
                retrain: str = "auto") -> int:
    stop = {"flag": False}

    def _stop(signum, _frame):
        log.info("signal %s received, stopping after this run", signum)
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    runs = 0
    while not stop["flag"]:
        started = time.monotonic()
        try:
            summary = run_once(settings, retrain=retrain)
            log.info("run ok: %s new events, %s windows scored in %ss",
                     summary["ingest"]["rows_new"], summary.get("scored"), summary["duration_s"])
        except LockedError as exc:
            log.warning("skipped: %s", exc)
        except Exception as exc:  # keep the loop alive; the next tick retries
            log.exception("pipeline run failed")
            log_run(settings, {"started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                               "status": "error", "error": str(exc)})
        runs += 1
        if max_runs is not None and runs >= max_runs:
            break
        sleep_for = max(0.0, every_s - (time.monotonic() - started))
        deadline = time.monotonic() + sleep_for
        while not stop["flag"] and time.monotonic() < deadline:
            time.sleep(min(1.0, deadline - time.monotonic()))
    return runs

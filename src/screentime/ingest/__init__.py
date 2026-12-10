"""Adapters that turn raw usage exports into canonical events (see screentime.schema)."""

from screentime.ingest.detect import detect_format, read_any

__all__ = ["detect_format", "read_any"]

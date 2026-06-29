"""Structured JSON logging.

Emitting logs as JSON (rather than free text) makes them machine-parseable by a
log aggregator (ELK, Loki, Datadog, ...) in a real deployment. A single
:func:`configure_logging` call swaps the root handler's formatter.
"""

from __future__ import annotations

import json
import logging


class JsonFormatter(logging.Formatter):
    """Render a log record as a single JSON line.

    Any extra fields attached to the record (e.g. ``request_id``,
    ``duration_ms``) are merged into the output, so callers can add structured
    context via ``logger.info(..., extra={...})``.
    """

    # Attributes present on every LogRecord; anything else is treated as a
    # user-supplied structured field.
    _RESERVED = set(logging.makeLogRecord({}).__dict__.keys()) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED:
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger to emit structured JSON lines."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

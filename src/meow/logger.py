import json
import logging
import logging.handlers
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_configured = False

LEVEL_ENV_VAR = "MEOW_LOG_LEVEL"
LOG_DIR_ENV_VAR = "MEOW_LOG_DIR"

DEFAULT_LEVEL = "INFO"
LOG_FILE_NAME = "meow.log"

MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 3

SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "meow.ai")
ENVIRONMENT = os.getenv("MEOW_ENVIRONMENT", "development")


class JsonFormatter(logging.Formatter):
    """Format logs as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "service": SERVICE_NAME,
            "environment": ENVIRONMENT,
            "message": record.getMessage(),
        }

        # Include custom fields passed through extra={}
        for key, value in record.__dict__.items():
            if key not in logging.LogRecord(
                "", 0, "", 0, "", (), None
            ).__dict__ and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(
    level: str | None = None,
    log_dir: str | Path | None = None,
) -> None:
    """Configure application-wide logging."""

    global _configured

    if _configured:
        return

    _configured = True

    level = (level or os.getenv(LEVEL_ENV_VAR) or DEFAULT_LEVEL).upper()

    log_dir = Path(log_dir or os.getenv(LOG_DIR_ENV_VAR, "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level, logging.INFO))

    # Avoid duplicate handlers on repeated initialization.
    if getattr(root, "_meow_configured", False):
        return

    root.handlers.clear()

    # Console: human-readable logs.
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # File: structured JSON logs.
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / LOG_FILE_NAME,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JsonFormatter())

    root.addHandler(console)
    root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Get a named application logger."""
    return logging.getLogger(name)


def get_audit_logger() -> logging.Logger:
    """Get the security audit logger."""
    return logging.getLogger("meow.audit")

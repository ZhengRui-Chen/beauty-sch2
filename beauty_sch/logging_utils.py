"""Logging helpers.

This project is a library first: it should not configure logging at import
time. Use `configure_logging()` in CLIs or scripts if you want a default setup.
"""

from __future__ import annotations

import logging

DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the `beauty_sch` namespace."""

    if name is None:
        return logging.getLogger("beauty_sch")
    if name.startswith("beauty_sch"):
        return logging.getLogger(name)
    return logging.getLogger(f"beauty_sch.{name}")


def configure_logging(
    *,
    level: int | str = "INFO",
    fmt: str = DEFAULT_LOG_FORMAT,
) -> None:
    """Configure root logging once (safe to call multiple times)."""

    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(level=level, format=fmt)

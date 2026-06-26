"""
Centralised logging setup.
"""
from __future__ import annotations

import logging
import sys


def setup_logging(level: str | None = None) -> None:
    from app.core.config import settings

    resolved_level = (level or settings.LOG_LEVEL).upper()

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))

    root = logging.getLogger()
    root.setLevel(resolved_level)
    root.handlers.clear()
    root.addHandler(handler)

    # Silence noisy third-party loggers
    for lib in ("httpx", "httpcore", "urllib3", "moviepy", "imageio"):
        logging.getLogger(lib).setLevel(logging.WARNING)

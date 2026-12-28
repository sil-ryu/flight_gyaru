"""Logging setup: rotating file log in the data directory plus console output."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

APP_NAME = "KageLive"


def data_dir() -> Path:
    """Per-user data directory. Overridable with KAGE_DATA_DIR (used by tests)."""
    override = os.environ.get("KAGE_DATA_DIR")
    if override:
        base = Path(override)
    else:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def log_path() -> Path:
    d = data_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / "kage_live.log"


_configured = False


def configure_logging(level: int = logging.INFO) -> Path:
    global _configured
    path = log_path()
    if _configured:
        return path
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)-14s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if sys.stderr is not None:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(fmt)
        ch.setLevel(logging.WARNING)
        root.addHandler(ch)
    _configured = True
    logging.getLogger(__name__).info("Logging to %s", path)
    return path

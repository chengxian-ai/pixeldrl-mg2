"""Lightweight logger that plays nicely with multi-process training."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"


def get_logger(name: str = "pixeldrl_mg", log_file: Optional[str] = None,
               level: int = logging.INFO, rank: int = 0) -> logging.Logger:
    """Get a configured logger. Only rank 0 logs by default in distributed mode."""
    logger = logging.getLogger(name)
    # Avoid duplicate handlers if called multiple times.
    if getattr(logger, "_pixeldrl_configured", False):
        return logger

    logger.setLevel(level if rank == 0 else logging.WARNING)
    logger.propagate = False
    fmt = logging.Formatter(_LOG_FORMAT)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None and rank == 0:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger._pixeldrl_configured = True  # type: ignore[attr-defined]
    return logger

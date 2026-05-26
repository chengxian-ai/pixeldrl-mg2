"""Checkpoint save / load with safe handling."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location: Optional[str] = None) -> Dict[str, Any]:
    """Load a checkpoint. Returns an empty dict if the file does not exist."""
    p = Path(path)
    if not p.exists():
        return {}
    return torch.load(p, map_location=map_location)

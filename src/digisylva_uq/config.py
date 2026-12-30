"""YAML configuration loader for digisylva-uncertainty-lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(cfg_path.parent.parent)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg.get("_root", ".")).resolve() / p

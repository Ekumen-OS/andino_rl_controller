# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""YAML config loader with dotted-key CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _deep_set(d: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def _coerce(s: str) -> Any:
    if s.lower() in ("true", "false"):
        return s.lower() == "true"

    if s.lower() in ("null", "none"):
        return None

    try:
        return int(s.replace("_", ""))
    except ValueError:
        pass

    try:
        return float(s)
    except ValueError:
        pass

    return s


@dataclass
class Config:
    """Wrapper for loaded YAML configuration data with dot-notation access."""

    data: dict

    def to_dict(self) -> dict:
        """Return the underlying config dict."""
        return self.data

    def to_yaml(self) -> str:
        """Serialize the config to a YAML string."""
        return yaml.safe_dump(self.data, sort_keys=False)

    def __getattr__(self, key: str) -> Any:
        if key == "data":
            raise AttributeError(key)
        if key not in self.data:
            raise AttributeError(key)
        val = self.data[key]
        return Config(val) if isinstance(val, dict) else val


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML config file and apply optional dotted-key overrides."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must be key=value: {ov!r}")

        k, v = ov.split("=", 1)
        _deep_set(data, k.strip(), _coerce(v.strip()))

    return Config(data)

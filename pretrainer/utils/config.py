"""Read and override a YAML run configuration."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path):
    """Return the YAML mapping stored in ``path``."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def apply_overrides(config, overrides):
    """Apply ``key.path=value`` overrides in place (values parsed as YAML).

    Example: ``--set model.pca.loss=cosine --set model.pca.alpha=0.7``.
    """
    for item in overrides or []:
        key, raw_value = item.split("=", 1)
        keys = [part for part in key.strip().split(".") if part]

        node = config
        for part in keys[:-1]:
            node = node.setdefault(part, {})
        node[keys[-1]] = yaml.safe_load(raw_value)
    return config

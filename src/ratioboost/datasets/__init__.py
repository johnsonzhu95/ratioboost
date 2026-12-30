"""Datasets that come with a ready-made schema."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from ..panel import Panel
from ..schema import PanelSchema
from . import aaer, bankruptcy, synthetic

LOADERS: dict[str, Callable[..., Panel]] = {
    "aaer": aaer.load,
    "bankruptcy": bankruptcy.load,
    "synthetic": synthetic.load,
}


def load_dataset(config: str | Mapping[str, Any]) -> Panel:
    """Load a built-in dataset or a CSV/Parquet file described by a schema.

    Examples of ``config``: ``"aaer"``, ``{"name": "synthetic", "seed": 1}`` or
    ``{"file": "panel.csv", "schema": "schema.yaml"}``.
    """
    options = {"name": config} if isinstance(config, str) else dict(config)
    if "file" in options:
        file, schema = str(options["file"]), options["schema"]
        parquet = file.endswith((".parquet", ".pq"))
        frame = pd.read_parquet(file) if parquet else pd.read_csv(file)
        is_path = isinstance(schema, str)
        return Panel(
            frame, PanelSchema.from_yaml(schema) if is_path else PanelSchema.from_dict(schema)
        )
    name = options.pop("name")
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(LOADERS)}")
    return LOADERS[name](**options)


__all__ = ["LOADERS", "aaer", "bankruptcy", "load_dataset", "synthetic"]

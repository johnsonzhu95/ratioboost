"""Declarative description of a financial-statement panel."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PeerFeature:
    """A characteristic that is ranked within each period.

    ``kind="level"`` ranks the item itself, ``kind="growth"`` ranks its log growth since the
    previous period.
    """

    name: str
    item: str
    kind: str = "level"

    def __post_init__(self) -> None:
        if self.kind not in ("level", "growth"):
            raise ValueError(f"peer feature {self.name!r}: kind must be 'level' or 'growth'")


@dataclass(frozen=True)
class PanelSchema:
    """Column roles of an entity-period panel.

    Parameters
    ----------
    entity, time
        Identifier columns. ``time`` must be an integer period index (fiscal year, or a running
        quarter number); two rows are consecutive if they differ by ``time_step``.
    monetary
        Items measured in currency units. They enter the pairwise ratio basis.
    counts, prices
        Non-monetary quantities (shares outstanding) and per-unit prices. They are not used in
        ratios directly, but may appear in ``products`` and ``peers``.
    products
        Derived monetary items, e.g. ``{"market_value": ("shares", "price")}``.
    peers
        Characteristics ranked within the cross-section of each period.
    groups
        Partition of the items used for aggregated explanations, e.g. statement sections.
    label, case
        Binary target and an optional identifier linking rows of the same event (one enforcement
        case covering several years, one default episode, ...). Missing labels mark context rows.
    ratios
        Precomputed ratio columns that only baseline detectors use.
    raw
        Order of the raw columns for detectors that use them. Defaults to
        ``monetary + counts + prices``.
    """

    entity: str
    time: str
    monetary: tuple[str, ...]
    counts: tuple[str, ...] = ()
    prices: tuple[str, ...] = ()
    products: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    peers: tuple[PeerFeature, ...] = ()
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    label: str | None = None
    case: str | None = None
    ratios: tuple[str, ...] = ()
    raw: tuple[str, ...] = ()
    time_step: int = 1

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for name in ("monetary", "counts", "prices", "ratios", "raw"):
            set_(self, name, tuple(getattr(self, name)))
        set_(self, "products", {k: tuple(v) for k, v in self.products.items()})
        set_(self, "groups", {k: tuple(v) for k, v in self.groups.items()})
        peers = (p if isinstance(p, PeerFeature) else PeerFeature(**p) for p in self.peers)
        set_(self, "peers", tuple(peers))
        if not self.raw:
            set_(self, "raw", self.monetary + self.counts + self.prices)
        self._validate()

    def _validate(self) -> None:
        base = self.monetary + self.counts + self.prices
        if len(set(base)) != len(base):
            raise ValueError("an item may have only one role")
        if len(self.ratio_items) < 2:
            raise ValueError("at least two monetary items are required")
        for name, factors in self.products.items():
            if name in base:
                raise ValueError(f"product {name!r} shadows a column")
            if len(factors) != 2 or not set(factors) <= set(base):
                raise ValueError(f"product {name!r} must combine two declared items")
        if unknown := set(self.raw) - set(base):
            raise ValueError(f"raw columns without a role: {sorted(unknown)}")
        items = set(self.ratio_items + self.counts + self.prices)
        if unknown := {p.item for p in self.peers} - items:
            raise ValueError(f"peer features refer to unknown items: {sorted(unknown)}")
        if len({p.name for p in self.peers}) != len(self.peers):
            raise ValueError("peer feature names must be unique")
        if self.groups:
            grouped = [i for members in self.groups.values() for i in members]
            if sorted(grouped) != sorted(items):
                raise ValueError("groups must partition the items exactly")

    @property
    def ratio_items(self) -> tuple[str, ...]:
        """Monetary items, including derived ones, that span the ratio basis."""
        return self.monetary + tuple(self.products)

    @property
    def items(self) -> tuple[str, ...]:
        """All items that can receive an attribution, ordered by group."""
        if self.groups:
            return tuple(i for members in self.groups.values() for i in members)
        return self.ratio_items + self.counts + self.prices

    @property
    def scaled_columns(self) -> tuple[str, ...]:
        """Columns that change when the monetary unit changes."""
        return self.monetary + self.prices

    @property
    def columns(self) -> tuple[str, ...]:
        """Columns a data frame needs for this schema."""
        optional = tuple(c for c in (self.label, self.case) if c)
        return (
            (self.entity, self.time)
            + self.monetary
            + self.counts
            + self.prices
            + self.ratios
            + optional
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, tuple):
                out[key] = list(value)
        out["products"] = {k: list(v) for k, v in self.products.items()}
        out["groups"] = {k: list(v) for k, v in self.groups.items()}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PanelSchema:
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PanelSchema:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def to_yaml(self, path: str | Path) -> None:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        Path(path).write_text(text, encoding="utf-8")


def size_and_growth(size: Sequence[str], growth: Sequence[str]) -> tuple[PeerFeature, ...]:
    """Shorthand for the usual peer view: ranks of size items and of growth rates."""
    return tuple(PeerFeature(f"size_{i}", i) for i in size) + tuple(
        PeerFeature(f"growth_{i}", i, "growth") for i in growth
    )

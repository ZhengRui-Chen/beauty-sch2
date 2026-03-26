"""Draw-oriented intermediate representation for schematic rendering.

This module defines simple typed dataclasses that describe what to draw
without deciding how to render it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PinAnchor:
    """A named anchor point on a symbol."""

    name: str
    x: float
    y: float
    side: str


@dataclass(frozen=True, slots=True)
class Symbol:
    """A drawable symbol with geometry and optional anchors."""

    symbol_id: str
    symbol_type: str
    x: float
    y: float
    width: float
    height: float
    rotation: int = 0
    label: str | None = None
    anchors: tuple[PinAnchor, ...] = ()


@dataclass(frozen=True, slots=True)
class WireSegment:
    """A single straight wire segment."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class Wire:
    """A wire represented by one or more segments."""

    net: str
    segments: tuple[WireSegment, ...]
    label: str | None = None


@dataclass(frozen=True, slots=True)
class Junction:
    """A junction marker location for branching wires."""

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Rail:
    """A named horizontal rail."""

    name: str
    y: float
    x1: float
    x2: float


@dataclass(slots=True)
class DrawCell:
    """Top-level draw container for one cell."""

    name: str
    width: float
    height: float
    symbols: list[Symbol] = field(default_factory=list)
    wires: list[Wire] = field(default_factory=list)
    junctions: list[Junction] = field(default_factory=list)
    rails: list[Rail] = field(default_factory=list)

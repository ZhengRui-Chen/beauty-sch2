"""Reusable glyph specifications for schematic symbol rendering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class GlyphAnchor:
    """A named anchor point inside a reusable glyph specification."""

    name: str
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class GlyphLine:
    """A line segment inside a reusable glyph specification."""

    x1: float
    y1: float
    x2: float
    y2: float
    role: str


@dataclass(frozen=True, slots=True)
class GlyphCircle:
    """A circle primitive inside a reusable glyph specification."""

    cx: float
    cy: float
    radius: float
    role: str
    fill: bool = False


class MosGlyphKind(StrEnum):
    """Supported reusable MOS-family glyph kinds."""

    NMOS = "nmos"
    PMOS = "pmos"
    TG_PAIR = "tg_pair"


GRID = 10.0


@dataclass(frozen=True, slots=True)
class GlyphSpec:
    """Reusable local geometry for one symbol glyph."""

    kind: MosGlyphKind
    width: float
    height: float
    anchors: tuple[GlyphAnchor, ...]
    lines: tuple[GlyphLine, ...]
    circles: tuple[GlyphCircle, ...] = ()

    def anchor_by_name(self, name: str) -> GlyphAnchor | None:
        """Return the named anchor if present."""

        for anchor in self.anchors:
            if anchor.name == name:
                return anchor
        return None


def build_mos_glyph(kind: MosGlyphKind) -> GlyphSpec:
    """Return a reusable glyph specification for a MOS-family symbol."""

    if kind == MosGlyphKind.NMOS:
        return _build_mos_single(kind=kind, bubble=False)
    if kind == MosGlyphKind.PMOS:
        return _build_mos_single(kind=kind, bubble=True)
    if kind == MosGlyphKind.TG_PAIR:
        return _build_tg_pair()
    raise ValueError(f"Unsupported glyph kind: {kind!r}")


def _build_mos_single(*, kind: MosGlyphKind, bubble: bool) -> GlyphSpec:
    width = 20.0
    height = 20.0
    gate_pin_x = 0.0
    source_x = width
    drain_x = width
    source_y = 0.0
    drain_y = height
    gate_x = 8.0
    channel_x = 16.0
    mid_y = height / 2.0
    source_inner_y = source_y + 4.0
    drain_inner_y = drain_y - 4.0

    anchors = (
        GlyphAnchor(name="G", x=gate_pin_x, y=mid_y),
        GlyphAnchor(name="S", x=source_x, y=source_y),
        GlyphAnchor(name="D", x=drain_x, y=drain_y),
    )
    lines = [
        GlyphLine(x1=gate_x, y1=2.0, x2=gate_x, y2=height - 2.0, role="gate"),
        GlyphLine(
            x1=channel_x,
            y1=source_inner_y,
            x2=channel_x,
            y2=drain_inner_y,
            role="channel",
        ),
        GlyphLine(
            x1=channel_x,
            y1=source_inner_y,
            x2=source_x,
            y2=source_inner_y,
            role="source_terminal",
        ),
        GlyphLine(
            x1=channel_x,
            y1=drain_inner_y,
            x2=drain_x,
            y2=drain_inner_y,
            role="drain_terminal",
        ),
        GlyphLine(
            x1=source_x,
            y1=source_y,
            x2=source_x,
            y2=source_inner_y,
            role="source_pin_stub",
        ),
        GlyphLine(
            x1=drain_x,
            y1=drain_inner_y,
            x2=drain_x,
            y2=drain_y,
            role="drain_pin_stub",
        ),
    ]
    circles: list[GlyphCircle] = []
    if bubble:
        bubble_cx = 5.0
        lines.append(
            GlyphLine(
                x1=gate_pin_x,
                y1=mid_y,
                x2=bubble_cx - 2.0,
                y2=mid_y,
                role="gate_link",
            )
        )
        circles.append(
            GlyphCircle(
                cx=bubble_cx,
                cy=mid_y,
                radius=2.0,
                role="bubble",
                fill=False,
            )
        )
    else:
        lines.append(
            GlyphLine(
                x1=gate_pin_x,
                y1=mid_y,
                x2=gate_x,
                y2=mid_y,
                role="gate_link",
            )
        )

    return GlyphSpec(
        kind=kind,
        width=width,
        height=height,
        anchors=anchors,
        lines=tuple(lines),
        circles=tuple(circles),
    )


def _build_tg_pair() -> GlyphSpec:
    width = 40.0
    height = 20.0
    mid_x = width / 2.0
    mid_y = height / 2.0
    left_channel_x = mid_x - 6.0
    right_channel_x = mid_x + 6.0
    top_y = 4.0
    bottom_y = height - 4.0

    return GlyphSpec(
        kind=MosGlyphKind.TG_PAIR,
        width=width,
        height=height,
        anchors=(
            GlyphAnchor(name="L", x=0.0, y=mid_y),
            GlyphAnchor(name="R", x=width, y=mid_y),
            GlyphAnchor(name="EN_N", x=mid_x, y=0.0),
            GlyphAnchor(name="EN_P", x=mid_x, y=height),
        ),
        lines=(
            GlyphLine(
                x1=0.0,
                y1=mid_y,
                x2=left_channel_x,
                y2=mid_y,
                role="left_terminal",
            ),
            GlyphLine(
                x1=right_channel_x,
                y1=mid_y,
                x2=width,
                y2=mid_y,
                role="right_terminal",
            ),
            GlyphLine(
                x1=left_channel_x,
                y1=top_y,
                x2=left_channel_x,
                y2=bottom_y,
                role="left_channel",
            ),
            GlyphLine(
                x1=right_channel_x,
                y1=top_y,
                x2=right_channel_x,
                y2=bottom_y,
                role="right_channel",
            ),
            GlyphLine(
                x1=mid_x,
                y1=0.0,
                x2=mid_x,
                y2=top_y,
                role="top_gate",
            ),
            GlyphLine(
                x1=mid_x,
                y1=bottom_y,
                x2=mid_x,
                y2=height,
                role="bottom_gate",
            ),
        ),
    )

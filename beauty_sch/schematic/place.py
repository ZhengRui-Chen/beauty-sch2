"""Deterministic placement from assembled blocks to absolute DrawIR geometry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from beauty_sch.schematic.assemble import AssembledBlock
from beauty_sch.schematic.draw_ir import (
    DrawCell,
    PinAnchor,
    Rail,
    Symbol,
    Wire,
    WireSegment,
)

LEFT_MARGIN = 40.0
RIGHT_MARGIN = 40.0
TOP_MARGIN = 20.0
RAIL_TO_BLOCK_GAP = 20.0
HORIZONTAL_GAP = 40.0
BLOCK_TO_BOTTOM_RAIL_GAP = 20.0
BOTTOM_MARGIN = 20.0


@dataclass(frozen=True, slots=True)
class PlacedBlock:
    """One assembled block translated into absolute coordinates."""

    assembled: AssembledBlock
    origin_x: float
    origin_y: float
    symbols: tuple[Symbol, ...]
    wires: tuple[Wire, ...]
    anchor_map: Mapping[str, PinAnchor]

    @property
    def block_id(self) -> str:
        """Expose the original block identifier."""

        return self.assembled.block_id


@dataclass(frozen=True, slots=True)
class PlacementResult:
    """Placement output containing the placed blocks and final DrawCell."""

    draw_cell: DrawCell
    placed_blocks: tuple[PlacedBlock, ...]


def place_blocks(
    name: str, assembled_blocks: Iterable[AssembledBlock]
) -> PlacementResult:
    """Place assembled blocks in a deterministic left-to-right row."""

    blocks = tuple(assembled_blocks)
    top_rail_y = TOP_MARGIN
    block_origin_y = top_rail_y + RAIL_TO_BLOCK_GAP

    cursor_x = LEFT_MARGIN
    placed_blocks: list[PlacedBlock] = []

    for assembled in blocks:
        fragment = assembled.fragment
        origin_x = cursor_x
        origin_y = block_origin_y

        absolute_symbols = tuple(
            _translate_symbol(symbol, dx=origin_x, dy=origin_y)
            for symbol in fragment.symbols
        )
        absolute_wires = tuple(
            _translate_wire(wire, dx=origin_x, dy=origin_y) for wire in fragment.wires
        )

        anchor_map: dict[str, PinAnchor] = {}
        for pin_name, anchor in assembled.anchor_map.items():
            anchor_map[pin_name] = PinAnchor(
                name=anchor.name,
                x=anchor.x + origin_x,
                y=anchor.y + origin_y,
                side=anchor.side,
            )

        placed_blocks.append(
            PlacedBlock(
                assembled=assembled,
                origin_x=origin_x,
                origin_y=origin_y,
                symbols=absolute_symbols,
                wires=absolute_wires,
                anchor_map=MappingProxyType(anchor_map),
            )
        )

        cursor_x += fragment.width + HORIZONTAL_GAP

    if blocks:
        content_right = cursor_x - HORIZONTAL_GAP
    else:
        content_right = LEFT_MARGIN
    canvas_width = max(LEFT_MARGIN + RIGHT_MARGIN, content_right + RIGHT_MARGIN)

    all_symbols = [symbol for block in placed_blocks for symbol in block.symbols]
    all_wires = [wire for block in placed_blocks for wire in block.wires]

    if all_symbols:
        max_symbol_bottom = max(symbol.y + symbol.height for symbol in all_symbols)
    else:
        max_symbol_bottom = block_origin_y
    max_wire_bottom = _max_wire_y(all_wires, default=block_origin_y)
    occupied_bottom = max(max_symbol_bottom, max_wire_bottom)

    bottom_rail_y = occupied_bottom + BLOCK_TO_BOTTOM_RAIL_GAP
    canvas_height = bottom_rail_y + BOTTOM_MARGIN

    draw_cell = DrawCell(
        name=name,
        width=canvas_width,
        height=canvas_height,
        symbols=all_symbols,
        wires=all_wires,
        rails=[
            Rail(name="VDD", y=top_rail_y, x1=0.0, x2=canvas_width),
            Rail(name="VSS", y=bottom_rail_y, x1=0.0, x2=canvas_width),
        ],
    )

    return PlacementResult(draw_cell=draw_cell, placed_blocks=tuple(placed_blocks))


def _translate_symbol(symbol: Symbol, *, dx: float, dy: float) -> Symbol:
    # Symbol anchors are local to the symbol geometry; convert them to
    # absolute scene coordinates together with the symbol translation.
    absolute_anchors = tuple(
        PinAnchor(
            name=anchor.name,
            x=symbol.x + dx + anchor.x,
            y=symbol.y + dy + anchor.y,
            side=anchor.side,
        )
        for anchor in symbol.anchors
    )
    return Symbol(
        symbol_id=symbol.symbol_id,
        symbol_type=symbol.symbol_type,
        x=symbol.x + dx,
        y=symbol.y + dy,
        width=symbol.width,
        height=symbol.height,
        rotation=symbol.rotation,
        label=symbol.label,
        anchors=absolute_anchors,
    )


def _translate_wire(wire: Wire, *, dx: float, dy: float) -> Wire:
    return Wire(
        net=wire.net,
        segments=tuple(_translate_segment(seg, dx=dx, dy=dy) for seg in wire.segments),
        label=wire.label,
    )


def _translate_segment(segment: WireSegment, *, dx: float, dy: float) -> WireSegment:
    return WireSegment(
        x1=segment.x1 + dx,
        y1=segment.y1 + dy,
        x2=segment.x2 + dx,
        y2=segment.y2 + dy,
    )


def _max_wire_y(wires: Iterable[Wire], *, default: float) -> float:
    max_y: float | None = None
    for wire in wires:
        for segment in wire.segments:
            segment_max = max(segment.y1, segment.y2)
            if max_y is None or segment_max > max_y:
                max_y = segment_max
    return max_y if max_y is not None else default

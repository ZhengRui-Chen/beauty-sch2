"""End-to-end schematic render pipeline helpers."""

from __future__ import annotations

from dataclasses import dataclass

from beauty_sch.cdl.connectivity import build_bipartite_multigraph
from beauty_sch.cdl.ir import Subckt
from beauty_sch.schematic.assemble import assemble_blocks
from beauty_sch.schematic.blocks import Block, extract_blocks
from beauty_sch.schematic.draw_ir import DrawCell
from beauty_sch.schematic.passes import reduce_to_fixedpoint
from beauty_sch.schematic.place import place_blocks
from beauty_sch.schematic.route import route_placement
from beauty_sch.schematic.svg import draw_cell_to_svg
from beauty_sch.schematic.switchgraph import build_switchgraph


@dataclass(frozen=True, slots=True)
class RenderResult:
    """End-to-end render output for one subckt."""

    blocks: tuple[Block, ...]
    draw_cell: DrawCell
    svg_text: str


def render_subckt(subckt: Subckt) -> RenderResult:
    """Render one flat subckt into blocks, routed draw cell, and SVG text."""

    bipartite = build_bipartite_multigraph(subckt)
    switchgraph = build_switchgraph(bipartite)
    reduced = reduce_to_fixedpoint(switchgraph)
    blocks = tuple(extract_blocks(reduced))
    assembled = assemble_blocks(blocks)
    placement = place_blocks(subckt.name, assembled)
    draw_cell = route_placement(placement)
    svg_text = draw_cell_to_svg(draw_cell)
    return RenderResult(blocks=blocks, draw_cell=draw_cell, svg_text=svg_text)

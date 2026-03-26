from __future__ import annotations

from beauty_sch.schematic.assemble import AssembledBlock, assemble_blocks
from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.draw_ir import PinAnchor, Symbol, Wire, WireSegment
from beauty_sch.schematic.place import place_blocks
from beauty_sch.schematic.templates import TemplateFragment


def _block(block_id: str, block_type: str, pins: tuple[BlockPin, ...]) -> Block:
    return Block(
        block_id=block_id,
        block_type=block_type,
        devices=(f"{block_id}_M0",),
        pins=pins,
        template_name=block_type.lower(),
    )


def _sample_blocks() -> list[Block]:
    inv = _block(
        "blk_inv",
        "INV",
        (
            BlockPin(name="A", net="IN_A"),
            BlockPin(name="Y", net="OUT_Y"),
            BlockPin(name="VDD", net="VDD"),
            BlockPin(name="VSS", net="VSS"),
        ),
    )
    tg = _block(
        "blk_tg",
        "TG",
        (
            BlockPin(name="L", net="DATA_IN"),
            BlockPin(name="R", net="DATA_OUT"),
            BlockPin(name="EN_N", net="CTRL_N"),
            BlockPin(name="EN_P", net="CTRL_P"),
        ),
    )
    return [inv, tg]


def _synthetic_assembled_with_symbol_anchor_and_deep_wire() -> AssembledBlock:
    block = _block(
        "blk_synth",
        "CUSTOM_OPAQUE",
        (
            BlockPin(name="P", net="NET_P"),
            BlockPin(name="Q", net="NET_Q"),
        ),
    )
    symbol_anchor = PinAnchor(name="P", x=1.0, y=2.0, side="left")
    fragment = TemplateFragment(
        template_name="synthetic",
        width=20.0,
        height=12.0,
        symbols=(
            Symbol(
                symbol_id="sym0",
                symbol_type="probe",
                x=4.0,
                y=6.0,
                width=8.0,
                height=8.0,
                anchors=(symbol_anchor,),
            ),
        ),
        anchors=(
            PinAnchor(name="P", x=0.0, y=8.0, side="left"),
            PinAnchor(name="Q", x=20.0, y=8.0, side="right"),
        ),
        wires=(
            Wire(
                net="NET_Q",
                segments=(WireSegment(x1=2.0, y1=60.0, x2=12.0, y2=60.0),),
            ),
        ),
    )
    return AssembledBlock(
        block=block,
        fragment=fragment,
        anchor_map={"P": fragment.anchors[0], "Q": fragment.anchors[1]},
    )


def test_place_blocks_puts_vdd_above_and_vss_below_all_symbols() -> None:
    placed = place_blocks("CELL_X1", assemble_blocks(_sample_blocks()))

    assert placed.draw_cell.symbols
    rails = {rail.name: rail for rail in placed.draw_cell.rails}
    assert "VDD" in rails
    assert "VSS" in rails

    min_symbol_y = min(symbol.y for symbol in placed.draw_cell.symbols)
    max_symbol_bottom = max(
        symbol.y + symbol.height for symbol in placed.draw_cell.symbols
    )
    assert rails["VDD"].y < min_symbol_y
    assert rails["VSS"].y > max_symbol_bottom
    assert rails["VDD"].x1 == 0.0
    assert rails["VDD"].x2 == placed.draw_cell.width
    assert rails["VSS"].x1 == 0.0
    assert rails["VSS"].x2 == placed.draw_cell.width


def test_place_blocks_positions_blocks_left_to_right_in_input_order() -> None:
    placed = place_blocks("CELL_X1", assemble_blocks(_sample_blocks()))

    block_ids = [block.block_id for block in placed.placed_blocks]
    origin_xs = [block.origin_x for block in placed.placed_blocks]

    assert block_ids == ["blk_inv", "blk_tg"]
    assert origin_xs == sorted(origin_xs)
    assert origin_xs[1] > origin_xs[0]


def test_place_blocks_is_deterministic_for_repeated_runs() -> None:
    assembled = assemble_blocks(_sample_blocks())
    placed1 = place_blocks("CELL_X1", assembled)
    placed2 = place_blocks("CELL_X1", assembled)

    symbols1 = [(s.symbol_id, s.x, s.y) for s in placed1.draw_cell.symbols]
    symbols2 = [(s.symbol_id, s.x, s.y) for s in placed2.draw_cell.symbols]
    rails1 = [(r.name, r.x1, r.y, r.x2) for r in placed1.draw_cell.rails]
    rails2 = [(r.name, r.x1, r.y, r.x2) for r in placed2.draw_cell.rails]
    origins1 = [(b.block_id, b.origin_x, b.origin_y) for b in placed1.placed_blocks]
    origins2 = [(b.block_id, b.origin_x, b.origin_y) for b in placed2.placed_blocks]
    anchor_maps1 = [
        sorted((name, anchor.x, anchor.y) for name, anchor in b.anchor_map.items())
        for b in placed1.placed_blocks
    ]
    anchor_maps2 = [
        sorted((name, anchor.x, anchor.y) for name, anchor in b.anchor_map.items())
        for b in placed2.placed_blocks
    ]

    assert (placed1.draw_cell.width, placed1.draw_cell.height) == (
        placed2.draw_cell.width,
        placed2.draw_cell.height,
    )
    assert symbols1 == symbols2
    assert rails1 == rails2
    assert origins1 == origins2
    assert anchor_maps1 == anchor_maps2


def test_place_blocks_translates_symbol_anchors_to_absolute_coordinates() -> None:
    assembled = _synthetic_assembled_with_symbol_anchor_and_deep_wire()
    placed = place_blocks("CELL_SYNTH", [assembled])

    symbol = placed.draw_cell.symbols[0]
    assert symbol.anchors
    # Local anchor (1,2) on symbol local origin (4,6) becomes absolute by block
    # translation: (origin_x + 5, origin_y + 8).
    expected_x = placed.placed_blocks[0].origin_x + 5.0
    expected_y = placed.placed_blocks[0].origin_y + 8.0
    assert symbol.anchors[0].x == expected_x
    assert symbol.anchors[0].y == expected_y


def test_place_blocks_bottom_rail_accounts_for_wires_below_symbols() -> None:
    assembled = _synthetic_assembled_with_symbol_anchor_and_deep_wire()
    placed = place_blocks("CELL_SYNTH", [assembled])

    rails = {rail.name: rail for rail in placed.draw_cell.rails}
    max_wire_y = max(
        max(segment.y1, segment.y2)
        for wire in placed.draw_cell.wires
        for segment in wire.segments
    )
    assert rails["VSS"].y > max_wire_y

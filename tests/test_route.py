from __future__ import annotations

from dataclasses import replace

from beauty_sch.schematic.assemble import assemble_blocks
from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.draw_ir import DrawCell, Rail
from beauty_sch.schematic.place import PlacementResult, place_blocks
from beauty_sch.schematic.route import route_placement


def _inv_block(
    block_id: str,
    in_net: str,
    out_net: str,
    *,
    power_net: str = "VDD",
    ground_net: str = "VSS",
) -> Block:
    return Block(
        block_id=block_id,
        block_type="INV",
        devices=(f"{block_id}_P", f"{block_id}_N"),
        pins=(
            BlockPin(name="A", net=in_net, side_hint="left"),
            BlockPin(name="Y", net=out_net, side_hint="right"),
            BlockPin(name="VDD", net=power_net, side_hint="top"),
            BlockPin(name="VSS", net=ground_net, side_hint="bottom"),
        ),
        template_name="inv",
    )


def _base_placement_two_blocks() -> PlacementResult:
    blocks = (
        _inv_block("inv0", "IN0", "N1"),
        _inv_block("inv1", "N1", "OUT0"),
    )
    return place_blocks("CELL_X1", assemble_blocks(blocks))


def test_route_connects_power_anchors_to_rails() -> None:
    placement = _base_placement_two_blocks()
    routed = route_placement(placement)
    rails = {rail.name: rail for rail in routed.rails}

    assert "VDD" in rails
    assert "VSS" in rails

    for placed_block in placement.placed_blocks:
        for rail_name in ("VDD", "VSS"):
            anchor = placed_block.anchor_map[rail_name]
            rail_y = rails[rail_name].y
            assert any(
                wire.net == rail_name
                and any(
                    segment.x1 == anchor.x
                    and segment.x2 == anchor.x
                    and {segment.y1, segment.y2} == {anchor.y, rail_y}
                    for segment in wire.segments
                )
                for wire in routed.wires
            )


def test_route_uses_axis_aligned_segments_for_inter_block_nets() -> None:
    placement = _base_placement_two_blocks()
    routed = route_placement(placement)

    n1_wires = [wire for wire in routed.wires if wire.net == "N1"]
    assert n1_wires
    assert all(
        segment.x1 == segment.x2 or segment.y1 == segment.y2
        for wire in n1_wires
        for segment in wire.segments
    )
    assert all(wire.label is None for wire in n1_wires)


def test_route_emits_junction_for_branch_net() -> None:
    blocks = (
        _inv_block("inv0", "IN0", "N1"),
        _inv_block("inv1", "N1", "OUT1"),
        _inv_block("inv2", "N1", "OUT2"),
    )
    placement = place_blocks("CELL_BRANCH", assemble_blocks(blocks))
    routed = route_placement(placement)

    assert any(wire.net == "N1" for wire in routed.wires)
    assert any(wire.net == "N1" and wire.label == "N1" for wire in routed.wires)
    assert routed.junctions


def test_route_derives_power_nets_from_present_rail_names() -> None:
    blocks = (
        _inv_block("inv0", "IN0", "N1", power_net="AVDD", ground_net="AVSS"),
        _inv_block("inv1", "N1", "OUT0", power_net="AVDD", ground_net="AVSS"),
    )
    placed = place_blocks("CELL_PWR_RENAMED", assemble_blocks(blocks))

    rails = []
    for rail in placed.draw_cell.rails:
        if rail.name == "VDD":
            rails.append(Rail(name="AVDD", y=rail.y, x1=rail.x1, x2=rail.x2))
        elif rail.name == "VSS":
            rails.append(Rail(name="AVSS", y=rail.y, x1=rail.x1, x2=rail.x2))
        else:
            rails.append(rail)
    replaced_cell = DrawCell(
        name=placed.draw_cell.name,
        width=placed.draw_cell.width,
        height=placed.draw_cell.height,
        symbols=list(placed.draw_cell.symbols),
        wires=list(placed.draw_cell.wires),
        junctions=list(placed.draw_cell.junctions),
        rails=rails,
    )
    custom_placement = replace(placed, draw_cell=replaced_cell)
    routed = route_placement(custom_placement)
    rails_by_name = {rail.name: rail for rail in routed.rails}

    for placed_block in custom_placement.placed_blocks:
        for rail_name in ("AVDD", "AVSS"):
            pin_name = next(
                pin.name
                for pin, _ in placed_block.assembled.iter_pin_anchors()
                if pin.net == rail_name
            )
            anchor = placed_block.anchor_map[pin_name]
            rail_y = rails_by_name[rail_name].y
            assert any(
                wire.net == rail_name
                and any(
                    segment.x1 == anchor.x
                    and segment.x2 == anchor.x
                    and {segment.y1, segment.y2} == {anchor.y, rail_y}
                    for segment in wire.segments
                )
                for wire in routed.wires
            )


def test_route_is_deterministic_across_repeated_runs() -> None:
    placement = _base_placement_two_blocks()
    routed1 = route_placement(placement)
    routed2 = route_placement(placement)

    wire_sig1 = sorted(
        (
            wire.net,
            wire.label or "",
            tuple((s.x1, s.y1, s.x2, s.y2) for s in wire.segments),
        )
        for wire in routed1.wires
    )
    wire_sig2 = sorted(
        (
            wire.net,
            wire.label or "",
            tuple((s.x1, s.y1, s.x2, s.y2) for s in wire.segments),
        )
        for wire in routed2.wires
    )
    junction_sig1 = sorted((j.x, j.y) for j in routed1.junctions)
    junction_sig2 = sorted((j.x, j.y) for j in routed2.junctions)

    assert wire_sig1 == wire_sig2
    assert junction_sig1 == junction_sig2

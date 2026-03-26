from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from beauty_sch.schematic.assemble import AssembledBlock, assemble_blocks
from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.draw_ir import DrawCell, PinAnchor, Rail, Symbol
from beauty_sch.schematic.place import PlacedBlock, PlacementResult, place_blocks
from beauty_sch.schematic.route import route_placement
from beauty_sch.schematic.templates import TemplateFragment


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


def _manual_signal_block(
    block_id: str,
    *,
    pin_name: str,
    net: str,
    anchor_x: float,
    anchor_y: float,
    side: str,
    symbol: Symbol | None = None,
) -> PlacedBlock:
    block = Block(
        block_id=block_id,
        block_type="ROUTE_TEST",
        devices=(f"{block_id}_DEV",),
        pins=(BlockPin(name=pin_name, net=net, side_hint=side),),
        template_name="route_test",
    )
    local_anchor = PinAnchor(name=pin_name, x=anchor_x, y=anchor_y, side=side)
    symbols = () if symbol is None else (symbol,)
    fragment = TemplateFragment(
        template_name="route_test",
        width=max(anchor_x, (symbol.x + symbol.width) if symbol is not None else 0.0)
        + 10.0,
        height=max(anchor_y, (symbol.y + symbol.height) if symbol is not None else 0.0)
        + 10.0,
        symbols=symbols,
        anchors=(local_anchor,),
    )
    assembled = AssembledBlock(
        block=block,
        fragment=fragment,
        anchor_map=MappingProxyType({pin_name: local_anchor}),
    )
    absolute_anchor = PinAnchor(name=pin_name, x=anchor_x, y=anchor_y, side=side)
    return PlacedBlock(
        assembled=assembled,
        origin_x=0.0,
        origin_y=0.0,
        symbols=symbols,
        wires=(),
        anchor_map=MappingProxyType({pin_name: absolute_anchor}),
    )


def _manual_placement(
    name: str,
    *,
    placed_blocks: tuple[PlacedBlock, ...],
    extra_symbols: tuple[Symbol, ...] = (),
) -> PlacementResult:
    symbols = [symbol for block in placed_blocks for symbol in block.symbols]
    symbols.extend(extra_symbols)
    max_x = max(
        (symbol.x + symbol.width for symbol in symbols),
        default=max(
            (
                anchor.x
                for block in placed_blocks
                for anchor in block.anchor_map.values()
            ),
            default=0.0,
        ),
    )
    max_y = max(
        (symbol.y + symbol.height for symbol in symbols),
        default=max(
            (
                anchor.y
                for block in placed_blocks
                for anchor in block.anchor_map.values()
            ),
            default=0.0,
        ),
    )
    draw_cell = DrawCell(
        name=name,
        width=max_x + 20.0,
        height=max_y + 20.0,
        symbols=symbols,
        wires=[],
        junctions=[],
        rails=[],
    )
    return PlacementResult(draw_cell=draw_cell, placed_blocks=placed_blocks)


def _segments_for_net(
    draw_cell: DrawCell, net: str
) -> list[tuple[float, float, float, float]]:
    return [
        (segment.x1, segment.y1, segment.x2, segment.y2)
        for wire in draw_cell.wires
        if wire.net == net
        for segment in wire.segments
    ]


def _segment_intersects_box(
    segment: tuple[float, float, float, float],
    box: tuple[float, float, float, float],
) -> bool:
    x1, y1, x2, y2 = segment
    left, top, right, bottom = box
    if y1 == y2:
        y = y1
        if not (top < y < bottom):
            return False
        seg_left = min(x1, x2)
        seg_right = max(x1, x2)
        return seg_left < right and seg_right > left
    if x1 == x2:
        x = x1
        if not (left < x < right):
            return False
        seg_top = min(y1, y2)
        seg_bottom = max(y1, y2)
        return seg_top < bottom and seg_bottom > top
    raise AssertionError("expected orthogonal segment")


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


def test_route_prefers_short_detour_over_conflicting_direct_path() -> None:
    source = _manual_signal_block(
        "src",
        pin_name="Y",
        net="N1",
        anchor_x=20.0,
        anchor_y=40.0,
        side="right",
    )
    sink = _manual_signal_block(
        "dst",
        pin_name="A",
        net="N1",
        anchor_x=140.0,
        anchor_y=40.0,
        side="left",
    )
    blocker = Symbol(
        symbol_id="blocker0",
        symbol_type="residual_box",
        x=60.0,
        y=20.0,
        width=40.0,
        height=40.0,
    )
    placement = _manual_placement(
        "CELL_DETOUR",
        placed_blocks=(source, sink),
        extra_symbols=(blocker,),
    )

    routed = route_placement(placement)
    n1_wires = [wire for wire in routed.wires if wire.net == "N1"]

    assert n1_wires
    assert all(wire.label is None for wire in n1_wires)
    assert _segments_for_net(routed, "N1") != [(20.0, 40.0, 140.0, 40.0)]
    assert not any(
        _segment_intersects_box(segment, (60.0, 20.0, 100.0, 60.0))
        for segment in _segments_for_net(routed, "N1")
    )


def test_route_degrades_to_stub_and_label_when_detours_are_too_ugly() -> None:
    source = _manual_signal_block(
        "src",
        pin_name="Y",
        net="N1",
        anchor_x=20.0,
        anchor_y=50.0,
        side="right",
    )
    sink = _manual_signal_block(
        "dst",
        pin_name="A",
        net="N1",
        anchor_x=80.0,
        anchor_y=50.0,
        side="left",
    )
    blocker = Symbol(
        symbol_id="blocker1",
        symbol_type="residual_box",
        x=40.0,
        y=20.0,
        width=20.0,
        height=60.0,
    )
    placement = _manual_placement(
        "CELL_LABEL",
        placed_blocks=(source, sink),
        extra_symbols=(blocker,),
    )

    routed = route_placement(placement)
    n1_wires = [wire for wire in routed.wires if wire.net == "N1"]

    assert n1_wires
    assert any(wire.label == "N1" for wire in n1_wires)
    assert all(
        abs(segment[2] - segment[0]) <= 20.0 and abs(segment[3] - segment[1]) <= 20.0
        for segment in _segments_for_net(routed, "N1")
    )
    assert not any(
        _segment_intersects_box(segment, (40.0, 20.0, 60.0, 80.0))
        for segment in _segments_for_net(routed, "N1")
    )


def test_route_allows_direct_pin_connection_without_conflict() -> None:
    source_symbol = Symbol(
        symbol_id="src_box",
        symbol_type="residual_box",
        x=0.0,
        y=10.0,
        width=20.0,
        height=20.0,
    )
    sink_symbol = Symbol(
        symbol_id="dst_box",
        symbol_type="residual_box",
        x=60.0,
        y=10.0,
        width=20.0,
        height=20.0,
    )
    source = _manual_signal_block(
        "src",
        pin_name="Y",
        net="N1",
        anchor_x=20.0,
        anchor_y=20.0,
        side="right",
        symbol=source_symbol,
    )
    sink = _manual_signal_block(
        "dst",
        pin_name="A",
        net="N1",
        anchor_x=60.0,
        anchor_y=20.0,
        side="left",
        symbol=sink_symbol,
    )
    placement = _manual_placement(
        "CELL_PIN_EXEMPT",
        placed_blocks=(source, sink),
    )

    routed = route_placement(placement)
    n1_wires = [wire for wire in routed.wires if wire.net == "N1"]

    assert n1_wires
    assert all(wire.label is None for wire in n1_wires)
    assert _segments_for_net(routed, "N1") == [(20.0, 20.0, 60.0, 20.0)]


def test_route_degrades_branch_net_and_drops_junction_when_conflicted() -> None:
    left = _manual_signal_block(
        "left",
        pin_name="Y",
        net="N1",
        anchor_x=20.0,
        anchor_y=80.0,
        side="right",
    )
    hub = _manual_signal_block(
        "hub",
        pin_name="A",
        net="N1",
        anchor_x=60.0,
        anchor_y=60.0,
        side="bottom",
    )
    right = _manual_signal_block(
        "right",
        pin_name="B",
        net="N1",
        anchor_x=100.0,
        anchor_y=80.0,
        side="left",
    )
    blocker = Symbol(
        symbol_id="blocker2",
        symbol_type="residual_box",
        x=30.0,
        y=10.0,
        width=60.0,
        height=50.0,
    )
    placement = _manual_placement(
        "CELL_BRANCH_LABEL",
        placed_blocks=(left, hub, right),
        extra_symbols=(blocker,),
    )

    routed = route_placement(placement)
    n1_wires = [wire for wire in routed.wires if wire.net == "N1"]

    assert n1_wires
    assert any(wire.label == "N1" for wire in n1_wires)
    assert not routed.junctions
    assert not any(
        _segment_intersects_box(segment, (30.0, 10.0, 90.0, 60.0))
        for segment in _segments_for_net(routed, "N1")
    )

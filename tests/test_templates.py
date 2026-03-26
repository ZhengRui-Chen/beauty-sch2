from __future__ import annotations

from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.draw_ir import WireSegment
from beauty_sch.schematic.templates import TemplateFragment, build_template_fragment


def _block(block_type: str, pins: tuple[BlockPin, ...]) -> Block:
    return Block(
        block_id=f"{block_type.lower()}_0",
        block_type=block_type,
        devices=("M0",),
        pins=pins,
        template_name=block_type.lower(),
    )


def _anchor_names(block: Block) -> set[str]:
    fragment = build_template_fragment(block)
    return {anchor.name for anchor in fragment.anchors}


def _segments_for_net(fragment: TemplateFragment, net: str) -> list[WireSegment]:
    return [
        segment
        for wire in fragment.wires
        if wire.net == net
        for segment in wire.segments
    ]


def test_inv_template_fragment_has_expected_anchors_and_deterministic_size() -> None:
    block = _block(
        "INV",
        (
            BlockPin(name="A", net="IN_A", side_hint="left"),
            BlockPin(name="Y", net="OUT_Y", side_hint="right"),
            BlockPin(name="VDD", net="PWR_TOP", side_hint="top"),
            BlockPin(name="VSS", net="GND_BOT", side_hint="bottom"),
        ),
    )

    fragment = build_template_fragment(block)
    fragment2 = build_template_fragment(block)

    assert _anchor_names(block) == {"A", "Y", "VDD", "VSS"}
    assert fragment.width == 80.0
    assert fragment.height == 100.0
    assert {wire.net for wire in fragment.wires} == {
        "GND_BOT",
        "IN_A",
        "OUT_Y",
        "PWR_TOP",
    }
    assert any(wire.net == "OUT_Y" for wire in fragment.wires)
    assert all(
        coordinate % 10.0 == 0.0
        for wire in fragment.wires
        for segment in wire.segments
        for coordinate in (segment.x1, segment.y1, segment.x2, segment.y2)
    )
    assert (fragment.width, fragment.height) == (fragment2.width, fragment2.height)


def test_inv_template_uses_pin_aligned_local_wiring() -> None:
    block = _block(
        "INV",
        (
            BlockPin(name="A", net="IN_A", side_hint="left"),
            BlockPin(name="Y", net="OUT_Y", side_hint="right"),
            BlockPin(name="VDD", net="PWR_TOP", side_hint="top"),
            BlockPin(name="VSS", net="GND_BOT", side_hint="bottom"),
        ),
    )

    fragment = build_template_fragment(block)

    # Gate links should terminate at the two transistor gate pins, not pass
    # through the transistor channel x-position.
    a_segments = [
        segment
        for wire in fragment.wires
        if wire.net == "IN_A"
        for segment in wire.segments
    ]
    assert any((segment.x2, segment.y2) == (30.0, 30.0) for segment in a_segments)
    assert any((segment.x2, segment.y2) == (30.0, 70.0) for segment in a_segments)

    vdd_segments = [
        segment
        for wire in fragment.wires
        if wire.net == "PWR_TOP"
        for segment in wire.segments
    ]
    vss_segments = [
        segment
        for wire in fragment.wires
        if wire.net == "GND_BOT"
        for segment in wire.segments
    ]
    y_segments = [
        segment
        for wire in fragment.wires
        if wire.net == "OUT_Y"
        for segment in wire.segments
    ]

    assert any((segment.x2, segment.y2) == (50.0, 20.0) for segment in vdd_segments)
    assert any((segment.x1, segment.y1) == (50.0, 80.0) for segment in vss_segments)
    assert any((segment.x1, segment.y1) == (50.0, 40.0) for segment in y_segments)
    assert any((segment.x2, segment.y2) == (50.0, 60.0) for segment in y_segments)


def test_nand2_template_fragment_has_expected_anchors_and_deterministic_size() -> None:
    block = _block(
        "NAND2",
        (
            BlockPin(name="A", net="A", side_hint="left"),
            BlockPin(name="B", net="B", side_hint="left"),
            BlockPin(name="Y", net="Y", side_hint="right"),
            BlockPin(name="VDD", net="VDD", side_hint="top"),
            BlockPin(name="VSS", net="VSS", side_hint="bottom"),
        ),
    )

    fragment = build_template_fragment(block)
    assert _anchor_names(block) == {"A", "B", "Y", "VDD", "VSS"}
    assert fragment.width == 100.0
    assert fragment.height == 120.0
    assert {"A", "B", "VDD", "VSS", "Y"} <= {wire.net for wire in fragment.wires}
    assert all(
        coordinate % 10.0 == 0.0
        for wire in fragment.wires
        for segment in wire.segments
        for coordinate in (segment.x1, segment.y1, segment.x2, segment.y2)
    )

    y_segments = _segments_for_net(fragment, "Y")
    assert any((segment.x1, segment.y1) == (40.0, 40.0) for segment in y_segments)
    assert any((segment.x1, segment.y1) == (80.0, 40.0) for segment in y_segments)
    assert not any(
        segment.x1 == segment.x2 == 60.0 and {segment.y1, segment.y2} == {40.0, 60.0}
        for segment in y_segments
    )
    assert any(
        segment.x1 == segment.x2 == 90.0 and {segment.y1, segment.y2} == {50.0, 60.0}
        for segment in y_segments
    )
    assert all(
        segment.x1 == segment.x2 or segment.y1 == segment.y2
        for wire in fragment.wires
        for segment in wire.segments
    )
    a_points = {
        (point_x, point_y)
        for wire in fragment.wires
        if wire.net == "A"
        for segment in wire.segments
        for point_x, point_y in ((segment.x1, segment.y1), (segment.x2, segment.y2))
    }
    b_points = {
        (point_x, point_y)
        for wire in fragment.wires
        if wire.net == "B"
        for segment in wire.segments
        for point_x, point_y in ((segment.x1, segment.y1), (segment.x2, segment.y2))
    }
    assert not (a_points & b_points)

    a_segments = _segments_for_net(fragment, "A")
    b_segments = _segments_for_net(fragment, "B")
    stack_segments = _segments_for_net(fragment, "nand2_0:stack")
    vss_segments = _segments_for_net(fragment, "VSS")

    assert any((segment.x2, segment.y2) == (20.0, 30.0) for segment in a_segments)
    assert any((segment.x2, segment.y2) == (40.0, 70.0) for segment in a_segments)
    assert any((segment.x2, segment.y2) == (60.0, 30.0) for segment in b_segments)
    assert any((segment.x2, segment.y2) == (40.0, 100.0) for segment in b_segments)
    assert stack_segments == [WireSegment(x1=60.0, y1=80.0, x2=60.0, y2=90.0)]
    assert any((segment.x1, segment.y1) == (60.0, 110.0) for segment in vss_segments)


def test_nor2_template_fragment_has_expected_anchors_and_deterministic_size() -> None:
    block = _block(
        "NOR2",
        (
            BlockPin(name="A", net="A", side_hint="left"),
            BlockPin(name="B", net="B", side_hint="left"),
            BlockPin(name="Y", net="Y", side_hint="right"),
            BlockPin(name="VDD", net="VDD", side_hint="top"),
            BlockPin(name="VSS", net="VSS", side_hint="bottom"),
        ),
    )

    fragment = build_template_fragment(block)
    assert _anchor_names(block) == {"A", "B", "Y", "VDD", "VSS"}
    assert fragment.width == 100.0
    assert fragment.height == 120.0
    assert {"A", "B", "VDD", "VSS", "Y"} <= {wire.net for wire in fragment.wires}
    assert all(
        coordinate % 10.0 == 0.0
        for wire in fragment.wires
        for segment in wire.segments
        for coordinate in (segment.x1, segment.y1, segment.x2, segment.y2)
    )

    y_segments = _segments_for_net(fragment, "Y")
    assert any((segment.x1, segment.y1) == (60.0, 70.0) for segment in y_segments)
    assert any((segment.x2, segment.y2) == (100.0, 60.0) for segment in y_segments)
    assert not any(
        segment.x1 == segment.x2 == 60.0 and {segment.y1, segment.y2} == {60.0, 80.0}
        for segment in y_segments
    )
    assert any(
        segment.x1 == segment.x2 == 90.0 and {segment.y1, segment.y2} == {60.0, 80.0}
        for segment in y_segments
    )
    assert all(
        segment.x1 == segment.x2 or segment.y1 == segment.y2
        for wire in fragment.wires
        for segment in wire.segments
    )
    a_points = {
        (point_x, point_y)
        for wire in fragment.wires
        if wire.net == "A"
        for segment in wire.segments
        for point_x, point_y in ((segment.x1, segment.y1), (segment.x2, segment.y2))
    }
    b_points = {
        (point_x, point_y)
        for wire in fragment.wires
        if wire.net == "B"
        for segment in wire.segments
        for point_x, point_y in ((segment.x1, segment.y1), (segment.x2, segment.y2))
    }
    assert not (a_points & b_points)

    a_segments = _segments_for_net(fragment, "A")
    b_segments = _segments_for_net(fragment, "B")
    pstack_segments = _segments_for_net(fragment, "nor2_0:pstack")
    vss_segments = _segments_for_net(fragment, "VSS")

    assert any((segment.x2, segment.y2) == (40.0, 30.0) for segment in a_segments)
    assert any((segment.x2, segment.y2) == (20.0, 100.0) for segment in a_segments)
    assert any((segment.x2, segment.y2) == (40.0, 60.0) for segment in b_segments)
    assert any((segment.x2, segment.y2) == (60.0, 100.0) for segment in b_segments)
    assert pstack_segments == [WireSegment(x1=60.0, y1=40.0, x2=60.0, y2=50.0)]
    assert any(
        {(segment.x1, segment.y1), (segment.x2, segment.y2)} & {(40.0, 90.0)}
        for segment in y_segments
    )
    assert any(
        {(segment.x1, segment.y1), (segment.x2, segment.y2)} & {(80.0, 90.0)}
        for segment in y_segments
    )
    assert any((segment.x1, segment.y1) == (40.0, 110.0) for segment in vss_segments)
    assert any((segment.x2, segment.y2) == (80.0, 110.0) for segment in vss_segments)


def test_tg_template_fragment_has_expected_anchors_and_deterministic_size() -> None:
    block = _block(
        "TG",
        (
            BlockPin(name="L", net="DATA_IN", side_hint="left"),
            BlockPin(name="R", net="DATA_OUT", side_hint="right"),
            BlockPin(name="EN_N", net="CTRL_N", side_hint="top"),
            BlockPin(name="EN_P", net="CTRL_P", side_hint="bottom"),
        ),
    )

    fragment = build_template_fragment(block)
    assert _anchor_names(block) == {"L", "R", "EN_N", "EN_P"}
    assert fragment.width == 100.0
    assert fragment.height == 80.0
    assert {wire.net for wire in fragment.wires} == {
        "CTRL_N",
        "CTRL_P",
        "DATA_IN",
        "DATA_OUT",
    }
    assert all(
        not (
            len(wire.segments) == 1
            and wire.segments[0].x1 == 0.0
            and wire.segments[0].x2 == fragment.width
        )
        for wire in fragment.wires
    )
    assert all(
        coordinate % 10.0 == 0.0
        for wire in fragment.wires
        for segment in wire.segments
        for coordinate in (segment.x1, segment.y1, segment.x2, segment.y2)
    )
    assert fragment.anchor_by_name("L") is not None
    assert fragment.anchor_by_name("MISSING") is None


def test_residual_template_fragment_has_anchors_for_all_pins() -> None:
    block = _block(
        "RESIDUAL",
        (
            BlockPin(name="N1", net="N1", side_hint="left", order_hint=0),
            BlockPin(name="N2", net="N2", side_hint="left", order_hint=1),
            BlockPin(name="N3", net="N3", side_hint="left", order_hint=2),
        ),
    )

    fragment = build_template_fragment(block)
    assert {anchor.name for anchor in fragment.anchors} == {"N1", "N2", "N3"}
    assert fragment.width == 120.0
    assert fragment.height == 80.0


def test_residual_template_height_scales_for_many_pins() -> None:
    block = _block(
        "RESIDUAL",
        tuple(
            BlockPin(name=f"N{i}", net=f"N{i}", side_hint="left", order_hint=i)
            for i in range(6)
        ),
    )

    fragment = build_template_fragment(block)
    assert fragment.height == 140.0
    assert max(anchor.y for anchor in fragment.anchors) <= fragment.height

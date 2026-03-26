from __future__ import annotations

from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.templates import build_template_fragment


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
    assert fragment.wires[0].net == "OUT_Y"
    assert (fragment.width, fragment.height) == (fragment2.width, fragment2.height)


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
    assert fragment.wires[0].net == "DATA_OUT"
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

from __future__ import annotations

import pytest

from beauty_sch.schematic.assemble import (
    AssembledBlock,
    assemble_block,
    assemble_blocks,
)
from beauty_sch.schematic.blocks import Block, BlockPin


def _block(block_id: str, block_type: str, pins: tuple[BlockPin, ...]) -> Block:
    return Block(
        block_id=block_id,
        block_type=block_type,
        devices=(f"{block_id}_M0",),
        pins=pins,
        template_name=block_type.lower(),
    )


def test_assemble_blocks_maps_each_block_to_one_fragment() -> None:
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

    assembled = assemble_blocks([inv, tg])

    assert len(assembled) == 2
    assert [item.block.block_id for item in assembled] == ["blk_inv", "blk_tg"]
    assert all(isinstance(item, AssembledBlock) for item in assembled)


def test_assembled_block_anchors_expose_block_pins() -> None:
    block = _block(
        "blk_nand2",
        "NAND2",
        (
            BlockPin(name="A", net="A"),
            BlockPin(name="B", net="B"),
            BlockPin(name="Y", net="Y"),
            BlockPin(name="VDD", net="VDD"),
            BlockPin(name="VSS", net="VSS"),
        ),
    )

    assembled = assemble_block(block)

    assert assembled.block_id == "blk_nand2"
    assert set(assembled.anchor_map) == {"A", "B", "Y", "VDD", "VSS"}
    for pin in block.pins:
        anchor = assembled.anchor_map[pin.name]
        assert anchor.name == pin.name
        assert assembled.fragment.anchor_by_name(pin.name) == anchor


def test_iter_pin_anchors_returns_pin_anchor_pairs_in_block_pin_order() -> None:
    block = _block(
        "blk_inv",
        "INV",
        (
            BlockPin(name="A", net="IN_A"),
            BlockPin(name="Y", net="OUT_Y"),
            BlockPin(name="VDD", net="VDD"),
            BlockPin(name="VSS", net="VSS"),
        ),
    )

    assembled = assemble_block(block)
    pin_anchor_pairs = assembled.iter_pin_anchors()

    assert tuple(pin.name for pin, _anchor in pin_anchor_pairs) == (
        "A",
        "Y",
        "VDD",
        "VSS",
    )
    assert tuple(anchor.name for _pin, anchor in pin_anchor_pairs) == (
        "A",
        "Y",
        "VDD",
        "VSS",
    )


def test_assemble_block_rejects_duplicate_pin_names() -> None:
    block = _block(
        "blk_dup",
        "INV",
        (
            BlockPin(name="A", net="IN_A"),
            BlockPin(name="A", net="IN_A_DUP"),
            BlockPin(name="Y", net="OUT_Y"),
            BlockPin(name="VDD", net="VDD"),
            BlockPin(name="VSS", net="VSS"),
        ),
    )

    with pytest.raises(ValueError, match="Duplicate block pin name"):
        assemble_block(block)


def test_assemble_block_unsupported_type_falls_back_to_residual_template() -> None:
    block = _block(
        "blk_custom",
        "CUSTOM_OPAQUE",
        (
            BlockPin(name="N1", net="N1"),
            BlockPin(name="N2", net="N2"),
            BlockPin(name="N3", net="N3"),
        ),
    )

    assembled = assemble_block(block)

    assert assembled.block_id == "blk_custom"
    assert assembled.fragment.template_name == "residual"
    assert set(assembled.anchor_map) == {"N1", "N2", "N3"}

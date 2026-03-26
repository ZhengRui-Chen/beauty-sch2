from __future__ import annotations

import pytest

from beauty_sch.schematic.blocks import Block, BlockCandidate, BlockPin


def test_block_pin_fields_are_preserved() -> None:
    pin = BlockPin(name="A", net="net_a", side_hint="left", order_hint=2)
    assert pin.name == "A"
    assert pin.net == "net_a"
    assert pin.side_hint == "left"
    assert pin.order_hint == 2


def test_block_candidate_devices_are_immutable_and_ordered() -> None:
    pin = BlockPin(name="Y", net="net_y", side_hint="right")
    candidate = BlockCandidate(
        candidate_id="cand_1",
        block_type="INV",
        devices=("MP0", "MN0"),
        pins=(pin,),
    )
    assert candidate.devices == ("MP0", "MN0")
    with pytest.raises(AttributeError):
        candidate.__setattr__("devices", candidate.devices + ("M_EXTRA",))


def test_block_devices_are_immutable_and_ordered() -> None:
    pin = BlockPin(name="A", net="net_a", side_hint="left")
    block = Block(
        block_id="blk_1",
        block_type="INV",
        devices=("MP0", "MN0"),
        pins=(pin,),
    )
    assert block.devices == ("MP0", "MN0")
    with pytest.raises(AttributeError):
        block.__setattr__("devices", block.devices + ("M_EXTRA",))


def test_block_candidate_rejects_empty_id_or_type() -> None:
    pin = BlockPin(name="A", net="net_a", side_hint="left")
    with pytest.raises(ValueError):
        BlockCandidate(
            candidate_id="",
            block_type="INV",
            devices=("M1",),
            pins=(pin,),
        )
    with pytest.raises(ValueError):
        BlockCandidate(
            candidate_id="cand_1",
            block_type="",
            devices=("M1",),
            pins=(pin,),
        )


def test_block_rejects_empty_id_or_type() -> None:
    pin = BlockPin(name="A", net="net_a", side_hint="left")
    with pytest.raises(ValueError):
        Block(
            block_id="",
            block_type="INV",
            devices=("M1",),
            pins=(pin,),
        )
    with pytest.raises(ValueError):
        Block(
            block_id="blk_1",
            block_type="",
            devices=("M1",),
            pins=(pin,),
        )

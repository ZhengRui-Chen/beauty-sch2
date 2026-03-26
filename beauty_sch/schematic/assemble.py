"""Assembly helpers from recognized blocks to local template fragments.

This module only performs block-local assembly. It does not assign global
coordinates or route inter-block nets.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from beauty_sch.schematic.blocks import Block, BlockPin
from beauty_sch.schematic.draw_ir import PinAnchor
from beauty_sch.schematic.templates import TemplateFragment, build_template_fragment


@dataclass(frozen=True, slots=True)
class AssembledBlock:
    """One assembled block ready for placement."""

    block: Block
    fragment: TemplateFragment
    anchor_map: Mapping[str, PinAnchor]

    @property
    def block_id(self) -> str:
        """Expose the original block identifier for downstream stages."""

        return self.block.block_id

    def anchor_for_pin(self, pin_name: str) -> PinAnchor:
        """Return anchor for the given semantic pin name."""

        anchor = self.anchor_map.get(pin_name)
        if anchor is None:
            raise KeyError(f"Unknown assembled pin {pin_name!r} in {self.block_id!r}")
        return anchor

    def iter_pin_anchors(self) -> tuple[tuple[BlockPin, PinAnchor], ...]:
        """Return `(pin, anchor)` pairs in `block.pins` order."""

        return tuple((pin, self.anchor_for_pin(pin.name)) for pin in self.block.pins)


def assemble_block(block: Block) -> AssembledBlock:
    """Assemble one block into its local template fragment."""

    fragment = build_template_fragment(block)

    anchor_map: dict[str, PinAnchor] = {}
    for pin in block.pins:
        if pin.name in anchor_map:
            raise ValueError(
                f"Duplicate block pin name {pin.name!r} in block {block.block_id!r}"
            )
        anchor = fragment.anchor_by_name(pin.name)
        if anchor is None:
            raise ValueError(
                f"Template {fragment.template_name!r} missing anchor {pin.name!r} "
                f"for block {block.block_id!r}"
            )
        anchor_map[pin.name] = anchor

    return AssembledBlock(
        block=block,
        fragment=fragment,
        anchor_map=MappingProxyType(anchor_map),
    )


def assemble_blocks(blocks: Iterable[Block]) -> list[AssembledBlock]:
    """Assemble blocks in input order."""

    return [assemble_block(block) for block in blocks]

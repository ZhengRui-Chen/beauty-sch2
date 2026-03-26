"""Local schematic template builders for MVP block rendering.

Templates in this module only define block-local geometry. They do not perform
global placement or routing.
"""

from __future__ import annotations

from dataclasses import dataclass

from beauty_sch.schematic.blocks import Block
from beauty_sch.schematic.draw_ir import PinAnchor, Symbol, Wire, WireSegment


@dataclass(frozen=True, slots=True)
class TemplateFragment:
    """A deterministic, local drawing fragment for one recognized block."""

    template_name: str
    width: float
    height: float
    symbols: tuple[Symbol, ...]
    anchors: tuple[PinAnchor, ...]
    wires: tuple[Wire, ...] = ()

    def anchor_by_name(self, name: str) -> PinAnchor | None:
        """Return the anchor with `name` if present."""

        for anchor in self.anchors:
            if anchor.name == name:
                return anchor
        return None


def build_template_fragment(block: Block) -> TemplateFragment:
    """Build a local template fragment for `block`."""

    block_type = block.block_type.upper()
    if block_type == "INV":
        return _build_inv_template(block)
    if block_type == "NAND2":
        return _build_nand2_template(block)
    if block_type == "NOR2":
        return _build_nor2_template(block)
    if block_type == "TG":
        return _build_tg_template(block)
    return _build_residual_template(block)


def _build_inv_template(block: Block) -> TemplateFragment:
    _require_pin_names(block, {"A", "Y", "VDD", "VSS"})
    width = 80.0
    height = 100.0
    anchors = _anchors_from_positions(
        {
            "A": (0.0, 50.0, "left"),
            "Y": (width, 50.0, "right"),
            "VDD": (40.0, 0.0, "top"),
            "VSS": (40.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos",
            symbol_type="pmos",
            x=24.0,
            y=20.0,
            width=20.0,
            height=24.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos",
            symbol_type="nmos",
            x=24.0,
            y=58.0,
            width=20.0,
            height=24.0,
        ),
    )
    wires = (
        Wire(
            net=_pin_net(block, "Y"),
            segments=(
                WireSegment(x1=34.0, y1=32.0, x2=34.0, y2=70.0),
                WireSegment(x1=34.0, y1=50.0, x2=80.0, y2=50.0),
            ),
        ),
    )
    return TemplateFragment(
        template_name="inv",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
        wires=wires,
    )


def _build_nand2_template(block: Block) -> TemplateFragment:
    _require_pin_names(block, {"A", "B", "Y", "VDD", "VSS"})
    width = 100.0
    height = 120.0
    anchors = _anchors_from_positions(
        {
            "A": (0.0, 36.0, "left"),
            "B": (0.0, 76.0, "left"),
            "Y": (width, 56.0, "right"),
            "VDD": (50.0, 0.0, "top"),
            "VSS": (50.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos_a",
            symbol_type="pmos",
            x=26.0,
            y=18.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:pmos_b",
            symbol_type="pmos",
            x=56.0,
            y=18.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_a",
            symbol_type="nmos",
            x=40.0,
            y=58.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_b",
            symbol_type="nmos",
            x=40.0,
            y=88.0,
            width=18.0,
            height=20.0,
        ),
    )
    return TemplateFragment(
        template_name="nand2",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
    )


def _build_nor2_template(block: Block) -> TemplateFragment:
    _require_pin_names(block, {"A", "B", "Y", "VDD", "VSS"})
    width = 100.0
    height = 120.0
    anchors = _anchors_from_positions(
        {
            "A": (0.0, 36.0, "left"),
            "B": (0.0, 76.0, "left"),
            "Y": (width, 56.0, "right"),
            "VDD": (50.0, 0.0, "top"),
            "VSS": (50.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos_a",
            symbol_type="pmos",
            x=40.0,
            y=18.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:pmos_b",
            symbol_type="pmos",
            x=40.0,
            y=48.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_a",
            symbol_type="nmos",
            x=26.0,
            y=88.0,
            width=18.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_b",
            symbol_type="nmos",
            x=56.0,
            y=88.0,
            width=18.0,
            height=20.0,
        ),
    )
    return TemplateFragment(
        template_name="nor2",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
    )


def _build_tg_template(block: Block) -> TemplateFragment:
    _require_pin_names(block, {"L", "R", "EN_N", "EN_P"})
    width = 100.0
    height = 80.0
    anchors = _anchors_from_positions(
        {
            "L": (0.0, 40.0, "left"),
            "R": (width, 40.0, "right"),
            "EN_N": (50.0, 0.0, "top"),
            "EN_P": (50.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:tg_pair",
            symbol_type="tg_pair",
            x=30.0,
            y=26.0,
            width=40.0,
            height=28.0,
        ),
    )
    wires = (
        Wire(
            net=_pin_net(block, "R"),
            segments=(WireSegment(x1=0.0, y1=40.0, x2=100.0, y2=40.0),),
        ),
    )
    return TemplateFragment(
        template_name="tg",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
        wires=wires,
    )


def _build_residual_template(block: Block) -> TemplateFragment:
    width = 120.0
    ordered_pins = tuple(sorted(block.pins, key=lambda p: (p.order_hint, p.name)))
    height = max(80.0, 20.0 + 20.0 * float(len(ordered_pins)))
    anchors = tuple(
        PinAnchor(
            name=pin.name,
            x=0.0,
            y=20.0 + float(index) * 20.0,
            side="left",
        )
        for index, pin in enumerate(ordered_pins)
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:residual_box",
            symbol_type="residual_box",
            x=20.0,
            y=10.0,
            width=80.0,
            height=height - 20.0,
            label="RESIDUAL",
        ),
    )
    return TemplateFragment(
        template_name="residual",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
    )


def _anchors_from_positions(
    positions: dict[str, tuple[float, float, str]],
) -> tuple[PinAnchor, ...]:
    return tuple(
        PinAnchor(name=name, x=x, y=y, side=side)
        for name, (x, y, side) in positions.items()
    )


def _require_pin_names(block: Block, required: set[str]) -> None:
    pin_names = {pin.name for pin in block.pins}
    missing = sorted(required - pin_names)
    if missing:
        raise ValueError(
            f"Block {block.block_id!r} ({block.block_type}) is missing pins: {missing}"
        )


def _pin_net(block: Block, name: str) -> str:
    for pin in block.pins:
        if pin.name == name:
            return pin.net
    raise ValueError(f"Block {block.block_id!r} missing pin {name!r}")

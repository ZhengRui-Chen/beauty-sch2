"""Local schematic template builders for MVP block rendering.

Templates in this module only define block-local geometry. They do not perform
global placement or routing.
"""

from __future__ import annotations

from dataclasses import dataclass

from beauty_sch.schematic.blocks import Block
from beauty_sch.schematic.draw_ir import PinAnchor, Symbol, Wire, WireSegment
from beauty_sch.schematic.glyphs import MosGlyphKind, build_mos_glyph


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
            "VDD": (50.0, 0.0, "top"),
            "VSS": (50.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos",
            symbol_type="pmos",
            x=30.0,
            y=20.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos",
            symbol_type="nmos",
            x=30.0,
            y=60.0,
            width=20.0,
            height=20.0,
        ),
    )
    wires = (
        Wire(
            net=_pin_net(block, "A"),
            segments=(
                WireSegment(x1=0.0, y1=50.0, x2=20.0, y2=50.0),
                WireSegment(x1=20.0, y1=30.0, x2=20.0, y2=70.0),
                WireSegment(x1=20.0, y1=30.0, x2=30.0, y2=30.0),
                WireSegment(x1=20.0, y1=70.0, x2=30.0, y2=70.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "VDD"),
            segments=(
                WireSegment(x1=50.0, y1=0.0, x2=50.0, y2=20.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "VSS"),
            segments=(
                WireSegment(x1=50.0, y1=80.0, x2=50.0, y2=100.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "Y"),
            segments=(
                WireSegment(x1=50.0, y1=40.0, x2=50.0, y2=60.0),
                WireSegment(x1=50.0, y1=50.0, x2=80.0, y2=50.0),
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
            "A": (0.0, 30.0, "left"),
            "B": (0.0, 90.0, "left"),
            "Y": (width, 60.0, "right"),
            "VDD": (60.0, 0.0, "top"),
            "VSS": (60.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos_a",
            symbol_type="pmos",
            x=20.0,
            y=20.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:pmos_b",
            symbol_type="pmos",
            x=60.0,
            y=20.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_a",
            symbol_type="nmos",
            x=40.0,
            y=60.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_b",
            symbol_type="nmos",
            x=40.0,
            y=90.0,
            width=20.0,
            height=20.0,
        ),
    )
    pmos_a_g_x, _ = _symbol_pin(symbols[0], "G")
    pmos_a_d_x, pmos_a_d_y = _symbol_pin(symbols[0], "D")
    pmos_b_g_x, _ = _symbol_pin(symbols[1], "G")
    pmos_b_d_x, pmos_b_d_y = _symbol_pin(symbols[1], "D")
    nmos_a_g_x, _ = _symbol_pin(symbols[2], "G")
    nmos_a_s_x, nmos_a_s_y = _symbol_pin(symbols[2], "S")
    nmos_a_d_x, nmos_a_d_y = _symbol_pin(symbols[2], "D")
    nmos_b_g_x, _ = _symbol_pin(symbols[3], "G")
    nmos_b_s_x, nmos_b_s_y = _symbol_pin(symbols[3], "S")
    nmos_b_d_x, nmos_b_d_y = _symbol_pin(symbols[3], "D")
    y_trunk_x = 90.0
    y_merge_y = 50.0
    wires = (
        Wire(
            net=_pin_net(block, "VDD"),
            segments=(
                WireSegment(x1=60.0, y1=0.0, x2=60.0, y2=20.0),
                WireSegment(x1=40.0, y1=20.0, x2=80.0, y2=20.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "A"),
            segments=(
                WireSegment(x1=0.0, y1=30.0, x2=10.0, y2=30.0),
                WireSegment(x1=10.0, y1=30.0, x2=10.0, y2=70.0),
                WireSegment(x1=10.0, y1=30.0, x2=pmos_a_g_x, y2=30.0),
                WireSegment(x1=10.0, y1=70.0, x2=nmos_a_g_x, y2=70.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "B"),
            segments=(
                WireSegment(x1=0.0, y1=90.0, x2=30.0, y2=90.0),
                WireSegment(x1=30.0, y1=30.0, x2=30.0, y2=100.0),
                WireSegment(x1=30.0, y1=30.0, x2=pmos_b_g_x, y2=30.0),
                WireSegment(x1=30.0, y1=100.0, x2=nmos_b_g_x, y2=100.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "Y"),
            segments=(
                WireSegment(x1=pmos_a_d_x, y1=pmos_a_d_y, x2=pmos_a_d_x, y2=y_merge_y),
                WireSegment(x1=pmos_b_d_x, y1=pmos_b_d_y, x2=pmos_b_d_x, y2=y_merge_y),
                WireSegment(x1=pmos_a_d_x, y1=y_merge_y, x2=y_trunk_x, y2=y_merge_y),
                WireSegment(x1=pmos_b_d_x, y1=y_merge_y, x2=y_trunk_x, y2=y_merge_y),
                WireSegment(x1=y_trunk_x, y1=y_merge_y, x2=y_trunk_x, y2=nmos_a_s_y),
                WireSegment(x1=nmos_a_s_x, y1=nmos_a_s_y, x2=y_trunk_x, y2=nmos_a_s_y),
                WireSegment(x1=y_trunk_x, y1=nmos_a_s_y, x2=100.0, y2=nmos_a_s_y),
            ),
        ),
        Wire(
            net=f"{block.block_id}:stack",
            segments=(
                WireSegment(x1=nmos_a_d_x, y1=nmos_a_d_y, x2=nmos_b_s_x, y2=nmos_b_s_y),
            ),
        ),
        Wire(
            net=_pin_net(block, "VSS"),
            segments=(
                WireSegment(x1=nmos_b_d_x, y1=nmos_b_d_y, x2=nmos_b_d_x, y2=120.0),
            ),
        ),
    )
    return TemplateFragment(
        template_name="nand2",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
        wires=wires,
    )


def _build_nor2_template(block: Block) -> TemplateFragment:
    _require_pin_names(block, {"A", "B", "Y", "VDD", "VSS"})
    width = 100.0
    height = 120.0
    anchors = _anchors_from_positions(
        {
            "A": (0.0, 30.0, "left"),
            "B": (0.0, 60.0, "left"),
            "Y": (width, 60.0, "right"),
            "VDD": (60.0, 0.0, "top"),
            "VSS": (60.0, height, "bottom"),
        }
    )
    symbols = (
        Symbol(
            symbol_id=f"{block.block_id}:pmos_a",
            symbol_type="pmos",
            x=40.0,
            y=20.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:pmos_b",
            symbol_type="pmos",
            x=40.0,
            y=50.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_a",
            symbol_type="nmos",
            x=20.0,
            y=90.0,
            width=20.0,
            height=20.0,
        ),
        Symbol(
            symbol_id=f"{block.block_id}:nmos_b",
            symbol_type="nmos",
            x=60.0,
            y=90.0,
            width=20.0,
            height=20.0,
        ),
    )
    pmos_a_g_x, _ = _symbol_pin(symbols[0], "G")
    pmos_a_s_x, pmos_a_s_y = _symbol_pin(symbols[0], "S")
    pmos_a_d_x, pmos_a_d_y = _symbol_pin(symbols[0], "D")
    pmos_b_g_x, _ = _symbol_pin(symbols[1], "G")
    pmos_b_s_x, pmos_b_s_y = _symbol_pin(symbols[1], "S")
    pmos_b_d_x, pmos_b_d_y = _symbol_pin(symbols[1], "D")
    nmos_a_g_x, _ = _symbol_pin(symbols[2], "G")
    nmos_a_s_x, nmos_a_s_y = _symbol_pin(symbols[2], "S")
    nmos_a_d_x, nmos_a_d_y = _symbol_pin(symbols[2], "D")
    nmos_b_g_x, _ = _symbol_pin(symbols[3], "G")
    nmos_b_s_x, nmos_b_s_y = _symbol_pin(symbols[3], "S")
    nmos_b_d_x, nmos_b_d_y = _symbol_pin(symbols[3], "D")
    y_bus_y = 80.0
    y_trunk_x = 90.0
    wires = (
        Wire(
            net=_pin_net(block, "VDD"),
            segments=(
                WireSegment(x1=60.0, y1=0.0, x2=60.0, y2=20.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "A"),
            segments=(
                WireSegment(x1=0.0, y1=30.0, x2=10.0, y2=30.0),
                WireSegment(x1=10.0, y1=30.0, x2=10.0, y2=100.0),
                WireSegment(x1=10.0, y1=30.0, x2=pmos_a_g_x, y2=30.0),
                WireSegment(x1=10.0, y1=100.0, x2=nmos_a_g_x, y2=100.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "B"),
            segments=(
                WireSegment(x1=0.0, y1=60.0, x2=30.0, y2=60.0),
                WireSegment(x1=30.0, y1=60.0, x2=30.0, y2=100.0),
                WireSegment(x1=30.0, y1=60.0, x2=pmos_b_g_x, y2=60.0),
                WireSegment(x1=30.0, y1=100.0, x2=nmos_b_g_x, y2=100.0),
            ),
        ),
        Wire(
            net=f"{block.block_id}:pstack",
            segments=(
                WireSegment(
                    x1=pmos_a_d_x,
                    y1=pmos_a_d_y,
                    x2=pmos_b_s_x,
                    y2=pmos_b_s_y,
                ),
            ),
        ),
        Wire(
            net=_pin_net(block, "Y"),
            segments=(
                WireSegment(x1=pmos_b_d_x, y1=pmos_b_d_y, x2=pmos_b_d_x, y2=y_bus_y),
                WireSegment(x1=nmos_a_s_x, y1=nmos_a_s_y, x2=nmos_a_s_x, y2=y_bus_y),
                WireSegment(x1=nmos_b_s_x, y1=nmos_b_s_y, x2=nmos_b_s_x, y2=y_bus_y),
                WireSegment(x1=nmos_a_s_x, y1=y_bus_y, x2=y_trunk_x, y2=y_bus_y),
                WireSegment(x1=y_trunk_x, y1=y_bus_y, x2=y_trunk_x, y2=60.0),
                WireSegment(x1=y_trunk_x, y1=60.0, x2=100.0, y2=60.0),
            ),
        ),
        Wire(
            net=_pin_net(block, "VSS"),
            segments=(
                WireSegment(x1=nmos_a_d_x, y1=nmos_a_d_y, x2=nmos_b_d_x, y2=nmos_b_d_y),
                WireSegment(x1=60.0, y1=nmos_a_d_y, x2=60.0, y2=120.0),
            ),
        ),
    )
    return TemplateFragment(
        template_name="nor2",
        width=width,
        height=height,
        symbols=symbols,
        anchors=anchors,
        wires=wires,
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
            y=30.0,
            width=40.0,
            height=20.0,
        ),
    )
    left_x, left_y = _symbol_pin(symbols[0], "L")
    right_x, right_y = _symbol_pin(symbols[0], "R")
    en_n_x, en_n_y = _symbol_pin(symbols[0], "EN_N")
    en_p_x, en_p_y = _symbol_pin(symbols[0], "EN_P")
    wires = (
        Wire(
            net=_pin_net(block, "L"),
            segments=(WireSegment(x1=0.0, y1=40.0, x2=left_x, y2=left_y),),
        ),
        Wire(
            net=_pin_net(block, "R"),
            segments=(WireSegment(x1=right_x, y1=right_y, x2=100.0, y2=40.0),),
        ),
        Wire(
            net=_pin_net(block, "EN_N"),
            segments=(WireSegment(x1=50.0, y1=0.0, x2=en_n_x, y2=en_n_y),),
        ),
        Wire(
            net=_pin_net(block, "EN_P"),
            segments=(WireSegment(x1=en_p_x, y1=en_p_y, x2=50.0, y2=80.0),),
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


def _symbol_pin(symbol: Symbol, pin_name: str) -> tuple[float, float]:
    glyph_kind = {
        "pmos": MosGlyphKind.PMOS,
        "nmos": MosGlyphKind.NMOS,
        "tg_pair": MosGlyphKind.TG_PAIR,
    }.get(symbol.symbol_type)
    if glyph_kind is None:
        raise ValueError(
            f"Unsupported symbol_type for pin lookup: {symbol.symbol_type}"
        )
    glyph = build_mos_glyph(glyph_kind)
    anchor = glyph.anchor_by_name(pin_name)
    if anchor is None:
        raise ValueError(
            f"Glyph {glyph_kind.value!r} does not expose pin {pin_name!r}"
        )
    return (symbol.x + anchor.x, symbol.y + anchor.y)

from __future__ import annotations

from beauty_sch.schematic.draw_ir import (
    DrawCell,
    Junction,
    PinAnchor,
    Rail,
    Symbol,
    Wire,
    WireSegment,
)


def test_draw_ir_geometry_values_are_retained() -> None:
    anchor_left = PinAnchor(name="A", x=0.0, y=10.0, side="left")
    anchor_right = PinAnchor(name="Y", x=40.0, y=10.0, side="right")
    symbol = Symbol(
        symbol_id="sym_inv",
        symbol_type="inv",
        x=10.0,
        y=20.0,
        width=40.0,
        height=20.0,
        rotation=0,
        label="INV",
        anchors=(anchor_left, anchor_right),
    )
    segment = WireSegment(x1=0.0, y1=10.0, x2=40.0, y2=10.0)
    wire = Wire(net="N1", segments=(segment,), label="N1")
    junction = Junction(x=20.0, y=10.0)
    rail = Rail(name="VDD", y=0.0, x1=0.0, x2=100.0)

    assert symbol.x == 10.0
    assert symbol.y == 20.0
    assert symbol.width == 40.0
    assert symbol.height == 20.0
    assert wire.segments[0].x2 == 40.0
    assert wire.segments[0].y2 == 10.0
    assert junction.x == 20.0
    assert junction.y == 10.0
    assert rail.name == "VDD"
    assert rail.y == 0.0
    assert rail.x1 == 0.0
    assert rail.x2 == 100.0


def test_symbol_anchor_order_is_preserved() -> None:
    anchors = (
        PinAnchor(name="A", x=0.0, y=10.0, side="left"),
        PinAnchor(name="B", x=0.0, y=20.0, side="left"),
        PinAnchor(name="Y", x=40.0, y=15.0, side="right"),
    )
    symbol = Symbol(
        symbol_id="sym_nand2",
        symbol_type="nand2",
        x=10.0,
        y=10.0,
        width=40.0,
        height=30.0,
        anchors=anchors,
    )

    assert tuple(anchor.name for anchor in symbol.anchors) == ("A", "B", "Y")


def test_draw_cell_defaults_start_empty() -> None:
    cell = DrawCell(name="INV_X1", width=120.0, height=80.0)

    assert cell.symbols == []
    assert cell.wires == []
    assert cell.junctions == []
    assert cell.rails == []

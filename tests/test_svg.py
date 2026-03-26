from __future__ import annotations

from beauty_sch.schematic.draw_ir import (
    DrawCell,
    Junction,
    Rail,
    Symbol,
    Wire,
    WireSegment,
)
from beauty_sch.schematic.svg import draw_cell_to_svg, normalize_svg


def _sample_draw_cell() -> DrawCell:
    return DrawCell(
        name="CELL_X1",
        width=220.0,
        height=140.0,
        symbols=[
            Symbol(
                symbol_id="sym_n0",
                symbol_type="nmos",
                x=60.0,
                y=58.0,
                width=20.0,
                height=24.0,
                label="MN0",
            ),
            Symbol(
                symbol_id="sym_box0",
                symbol_type="residual_box",
                x=120.0,
                y=50.0,
                width=60.0,
                height=40.0,
                label="RESIDUAL",
            ),
        ],
        wires=[
            Wire(
                net="N1",
                segments=(
                    WireSegment(x1=40.0, y1=80.0, x2=100.0, y2=80.0),
                    WireSegment(x1=100.0, y1=80.0, x2=100.0, y2=40.0),
                ),
                label="N1",
            ),
            Wire(
                net="VDD",
                segments=(WireSegment(x1=70.0, y1=58.0, x2=70.0, y2=20.0),),
                label=None,
            ),
        ],
        junctions=[Junction(x=100.0, y=80.0)],
        rails=[
            Rail(name="VDD", y=20.0, x1=0.0, x2=220.0),
            Rail(name="VSS", y=120.0, x1=0.0, x2=220.0),
        ],
    )


def test_draw_cell_to_svg_contains_expected_primitives_and_labels() -> None:
    svg = draw_cell_to_svg(_sample_draw_cell())

    assert "<svg" in svg
    assert "</svg>" in svg
    assert 'stroke="#111"' in svg
    assert 'fill="none"' in svg
    assert 'id="cell-cell_x1"' in svg
    assert "<title>CELL_X1</title>" in svg
    assert "<line " in svg
    assert "<rect " in svg
    assert "<circle " in svg
    assert ">VDD<" in svg
    assert ">VSS<" in svg
    assert ">N1<" in svg
    assert ">MN0<" in svg
    assert ">RESIDUAL<" in svg


def test_draw_cell_to_svg_normalized_snapshot() -> None:
    svg = draw_cell_to_svg(_sample_draw_cell())
    normalized = normalize_svg(svg)

    expected = "\n".join(
        [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" id="cell-cell_x1" '
                'width="220" height="140" viewBox="0 0 220 140">'
            ),
            "<title>CELL_X1</title>",
            '<g id="rails">',
            (
                '<line x1="0" y1="20" x2="220" y2="20" class="rail rail-vdd" '
                'stroke="#111" stroke-width="2" stroke-linecap="round" />'
            ),
            (
                '<line x1="0" y1="120" x2="220" y2="120" class="rail rail-vss" '
                'stroke="#111" stroke-width="2" stroke-linecap="round" />'
            ),
            (
                '<text x="4" y="16" class="label rail-label" fill="#111" '
                'font-size="12">VDD</text>'
            ),
            (
                '<text x="4" y="116" class="label rail-label" fill="#111" '
                'font-size="12">VSS</text>'
            ),
            "</g>",
            '<g id="wires">',
            (
                '<line x1="40" y1="80" x2="100" y2="80" class="wire wire-n1" '
                'stroke="#111" stroke-width="1.5" stroke-linecap="round" />'
            ),
            (
                '<line x1="100" y1="80" x2="100" y2="40" class="wire wire-n1" '
                'stroke="#111" stroke-width="1.5" stroke-linecap="round" />'
            ),
            (
                '<line x1="70" y1="58" x2="70" y2="20" class="wire wire-vdd" '
                'stroke="#111" stroke-width="1.5" stroke-linecap="round" />'
            ),
            (
                '<text x="104" y="76" class="label wire-label" fill="#111" '
                'font-size="12">N1</text>'
            ),
            "</g>",
            '<g id="symbols">',
            (
                '<rect x="60" y="58" width="20" height="24" '
                'class="symbol symbol-nmos" fill="none" stroke="#111" '
                'stroke-width="1.5" />'
            ),
            (
                '<rect x="120" y="50" width="60" height="40" '
                'class="symbol symbol-residual_box" fill="none" stroke="#111" '
                'stroke-width="1.5" />'
            ),
            (
                '<text x="62" y="54" class="label symbol-label" fill="#111" '
                'font-size="12">MN0</text>'
            ),
            (
                '<text x="122" y="46" class="label symbol-label" fill="#111" '
                'font-size="12">RESIDUAL</text>'
            ),
            "</g>",
            '<g id="junctions">',
            '<circle cx="100" cy="80" r="2" class="junction" fill="#111" />',
            "</g>",
            "</svg>",
        ]
    )

    assert normalized == expected

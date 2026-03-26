from __future__ import annotations

from beauty_sch.cdl.ir import DeviceKind, MosDevice, MosPins, Subckt
from beauty_sch.schematic import RenderResult, render_subckt


def test_render_subckt_runs_end_to_end_and_returns_svg() -> None:
    subckt = Subckt(
        name="INV_X1",
        ports=["A", "Y", "VDD", "VSS"],
        devices=[
            MosDevice(
                name="MP0",
                kind=DeviceKind.PMOS,
                pins=MosPins(d="Y", g="A", s="VDD", b="VDD"),
                model="pfet",
            ),
            MosDevice(
                name="MN0",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="Y", g="A", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )

    result = render_subckt(subckt)

    assert isinstance(result, RenderResult)
    assert isinstance(result.blocks, tuple)
    assert result.blocks
    assert any(block.block_type == "INV" for block in result.blocks)
    assert result.draw_cell.name == "INV_X1"
    assert "<svg" in result.svg_text
    assert "<title>INV_X1</title>" in result.svg_text
    assert ">VDD<" in result.svg_text
    assert ">VSS<" in result.svg_text

    result_again = render_subckt(subckt)
    assert result.svg_text == result_again.svg_text

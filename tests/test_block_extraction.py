from __future__ import annotations

from pathlib import Path

from beauty_sch.cdl import (
    CdlDeviceMapping,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    PinRole,
    Subckt,
    parse_cdl_file,
)
from beauty_sch.cdl.connectivity import build_bipartite_multigraph
from beauty_sch.cdl.ir import DeviceKind, MosDevice, MosPins
from beauty_sch.schematic.blocks import Block, extract_blocks
from beauty_sch.schematic.passes import reduce_to_fixedpoint
from beauty_sch.schematic.switchgraph import build_switchgraph


def _nfet_pfet_mapping() -> CdlDeviceMapping:
    return CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            )
        },
        model_patterns=[
            ModelPatternDef(
                pattern=r"^nfet$", kind=DeviceKind.NMOS, allowed_prefixes=("M",)
            ),
            ModelPatternDef(
                pattern=r"^pfet$", kind=DeviceKind.PMOS, allowed_prefixes=("M",)
            ),
        ],
        options=MappingOptions(case_insensitive_model=True),
    )


def _extract_block_models(subckt: Subckt) -> list[Block]:
    reduced = reduce_to_fixedpoint(
        build_switchgraph(build_bipartite_multigraph(subckt))
    )
    return extract_blocks(reduced)


def _extract_blocks(subckt: Subckt) -> list[str]:
    return [block.block_type for block in _extract_block_models(subckt)]


def test_extract_inv_block_for_simple_inverter() -> None:
    subckt = Subckt(
        name="INV",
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

    block_types = _extract_blocks(subckt)
    assert block_types.count("INV") == 1
    assert "RESIDUAL" not in block_types
    inv_block = next(
        block for block in _extract_block_models(subckt) if block.block_type == "INV"
    )
    pin_map = {pin.name: pin.net for pin in inv_block.pins}
    assert pin_map == {"A": "A", "Y": "Y", "VDD": "VDD", "VSS": "VSS"}


def test_extract_nand2_block_for_two_input_nand() -> None:
    subckt = Subckt(
        name="NAND2",
        ports=["A", "B", "Y", "VDD", "VSS"],
        devices=[
            MosDevice(
                name="MN0",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="Y", g="A", s="MID", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="MN1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="MID", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="MP0",
                kind=DeviceKind.PMOS,
                pins=MosPins(d="Y", g="A", s="VDD", b="VDD"),
                model="pfet",
            ),
            MosDevice(
                name="MP1",
                kind=DeviceKind.PMOS,
                pins=MosPins(d="Y", g="B", s="VDD", b="VDD"),
                model="pfet",
            ),
        ],
    )

    block_types = _extract_blocks(subckt)
    assert block_types.count("NAND2") == 1
    assert "RESIDUAL" not in block_types


def test_extract_nor2_block_for_two_input_nor() -> None:
    subckt = Subckt(
        name="NOR2",
        ports=["A", "B", "Y", "VDD", "VSS"],
        devices=[
            MosDevice(
                name="MP0",
                kind=DeviceKind.PMOS,
                pins=MosPins(d="Y", g="A", s="MID", b="VDD"),
                model="pfet",
            ),
            MosDevice(
                name="MP1",
                kind=DeviceKind.PMOS,
                pins=MosPins(d="MID", g="B", s="VDD", b="VDD"),
                model="pfet",
            ),
            MosDevice(
                name="MN0",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="Y", g="A", s="VSS", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="MN1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="Y", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )

    block_types = _extract_blocks(subckt)
    assert block_types.count("NOR2") == 1
    assert "RESIDUAL" not in block_types


def test_extract_tg_block_from_fixture() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__tg_x1.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["TG_X1"]

    block_types = _extract_blocks(subckt)
    assert block_types.count("TG") == 1
    assert "RESIDUAL" not in block_types


def test_extract_residual_block_for_uncovered_devices() -> None:
    subckt = Subckt(
        name="INV_PLUS_EXTRA",
        ports=["A", "Y", "EN", "VDD", "VSS"],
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
            MosDevice(
                name="MNX",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="N1", g="EN", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )

    reduced = reduce_to_fixedpoint(
        build_switchgraph(build_bipartite_multigraph(subckt))
    )
    blocks = extract_blocks(reduced)
    block_types = [block.block_type for block in blocks]
    assert block_types.count("INV") == 1
    assert block_types.count("RESIDUAL") == 1
    residual = next(block for block in blocks if block.block_type == "RESIDUAL")
    assert residual.devices == ("MNX",)


def test_primitive_extraction_is_scoped_to_top_level_ports_for_and2_fixture() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__and2_x4.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["AND2_X4"]

    block_types = _extract_blocks(subckt)
    assert block_types == ["RESIDUAL"]


def test_inv_requires_power_and_ground_to_be_top_level_ports() -> None:
    subckt = Subckt(
        name="INV_LOCAL_SUPPLY",
        ports=["A", "Y"],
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

    block_types = _extract_blocks(subckt)
    assert block_types == ["RESIDUAL"]

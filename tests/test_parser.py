from __future__ import annotations

from pathlib import Path

import pytest

from beauty_sch.cdl import (
    CdlDeviceMapping,
    CdlUnknownModelError,
    CdlUnsupportedFeatureError,
    DeviceKind,
    LineFormat,
    ModelDef,
    PinRole,
    parse_cdl_file,
    parse_cdl_text,
)


def _mapping() -> CdlDeviceMapping:
    return CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            ),
            "D": LineFormat(prefix="D", pin_roles=(PinRole.A, PinRole.C)),
        },
        models={
            "nch": ModelDef(name="nch", kind=DeviceKind.NMOS, allowed_prefixes=("M",)),
            "pch": ModelDef(name="pch", kind=DeviceKind.PMOS, allowed_prefixes=("M",)),
            "dio": ModelDef(name="dio", kind=DeviceKind.DIODE, allowed_prefixes=("D",)),
        },
    )


def test_parse_simple_subckt_with_devices() -> None:
    text = """
    * comment line
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    M2 Y A VDD VDD pch w=2u l=60n
    D1 Y VSS dio area=1
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    assert "INV" in netlist.subckts
    subckt = netlist.subckts["INV"]
    assert subckt.ports == ["A", "Y", "VDD", "VSS"]
    assert [d.kind for d in subckt.devices] == [
        DeviceKind.NMOS,
        DeviceKind.PMOS,
        DeviceKind.DIODE,
    ]


def test_parse_subckt_and_global_params() -> None:
    text = """
    .param global_foo=1
    .subckt TOP A B
    .param q=3
    M1 A B B B nch w=1u
    .ends TOP
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("p.cdl"))
    subckt = netlist.subckts["TOP"]
    assert netlist.global_params == {}
    assert subckt.params == {}


def test_subckt_header_params_are_rejected() -> None:
    text = """
    .subckt TOP A B params: p=2
    M1 A B B B nch w=1u
    .ends TOP
    """
    with pytest.raises(CdlUnsupportedFeatureError):
        parse_cdl_text(text, mapping=_mapping(), source=Path("h.cdl"))


def test_unknown_model_raises_with_model_name() -> None:
    text = """
    .subckt S A B C D
    M1 A B C D xyz w=1u
    .ends S
    """
    with pytest.raises(CdlUnknownModelError) as excinfo:
        parse_cdl_text(text, mapping=_mapping(), source=Path("u.cdl"))
    assert excinfo.value.model == "xyz"


def test_unsupported_prefix_raises() -> None:
    text = """
    .subckt S A B
    R1 A B 1k
    .ends S
    """
    with pytest.raises(CdlUnsupportedFeatureError) as excinfo:
        parse_cdl_text(text, mapping=_mapping(), source=Path("r.cdl"))
    assert "Unsupported instance prefix" in str(excinfo.value)


def test_parse_fixture_subckt_file() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_lib__generic_and2.spi")
    netlist = parse_cdl_file(path, mapping=_mapping())
    assert list(netlist.subckts) == ["GENERIC_AND2"]
    subckt = netlist.subckts["GENERIC_AND2"]
    assert subckt.ports == ["A", "B", "Y", "VDD", "VSS"]
    assert len(subckt.devices) == 6
    assert sum(1 for d in subckt.devices if d.kind == DeviceKind.NMOS) == 3
    assert sum(1 for d in subckt.devices if d.kind == DeviceKind.PMOS) == 3
    assert subckt.loc.file == path
    assert subckt.devices[0].loc.file == path

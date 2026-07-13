from __future__ import annotations

from pathlib import Path

import networkx as nx

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    MosDevice,
    PinRole,
    Subckt,
    parse_cdl_file,
)

DFF_FIXTURE = Path("tests/fixtures/cdl/valid/generic_cells__dffq_x1.cdl")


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


def _load_dff() -> tuple[Subckt, dict[str, MosDevice]]:
    """Load the DFF fixture and return its MOS devices by instance name."""

    netlist = parse_cdl_file(DFF_FIXTURE, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["DFFQ_X1"]
    devices = {
        device.name: device
        for device in subckt.devices
        if isinstance(device, MosDevice)
    }
    return subckt, devices


def _inverter_relations(devices: dict[str, MosDevice]) -> set[tuple[str, str]]:
    """Return ``(input, output)`` pairs for complementary static inverters."""

    pmos_relations = {
        (device.pins.g, device.pins.d)
        for device in devices.values()
        if device.kind == DeviceKind.PMOS
        and device.pins.s == "VDD"
        and device.pins.b == "VDD"
    }
    nmos_relations = {
        (device.pins.g, device.pins.d)
        for device in devices.values()
        if device.kind == DeviceKind.NMOS
        and device.pins.s == "VSS"
        and device.pins.b == "VSS"
    }
    return pmos_relations & nmos_relations


def _transmission_gates(
    devices: dict[str, MosDevice],
) -> dict[frozenset[str], tuple[MosDevice, MosDevice]]:
    """Return parallel NMOS/PMOS pairs keyed by diffusion endpoints."""

    candidates: dict[frozenset[str], dict[DeviceKind, MosDevice]] = {}
    for device in devices.values():
        endpoints = frozenset((device.pins.d, device.pins.s))
        candidates.setdefault(endpoints, {})[device.kind] = device
    return {
        endpoints: (by_kind[DeviceKind.NMOS], by_kind[DeviceKind.PMOS])
        for endpoints, by_kind in candidates.items()
        if DeviceKind.NMOS in by_kind and DeviceKind.PMOS in by_kind
    }


def _tg_is_on(
    nmos: MosDevice,
    pmos: MosDevice,
    *,
    clock: int,
) -> bool:
    """Evaluate ideal TG enablement under ``CKB = not CK``."""

    values = {"CK": clock, "CKB": 1 - clock}
    return values[nmos.pins.g] == 1 and values[pmos.pins.g] == 0


def test_real_dff_has_exact_static_latch_topology() -> None:
    """The 14T DFF has two explicit cross-coupled static latch cores."""

    subckt, devices = _load_dff()

    assert subckt.ports == ["D", "CK", "Q", "VDD", "VSS"]
    assert set(devices) == {
        "MCKP0",
        "MCKN0",
        "MTGN0",
        "MTGP0",
        "MMP0",
        "MMN0",
        "MFBP0",
        "MFBN0",
        "MTG1N0",
        "MTG1P0",
        "MSP0",
        "MSN0",
        "MOP0",
        "MON0",
    }
    assert len(subckt.devices) == 14

    inverter_relations = _inverter_relations(devices)
    assert inverter_relations == {
        ("CK", "CKB"),
        ("M", "S"),
        ("S", "M"),
        ("Q", "QB"),
        ("QB", "Q"),
    }

    dependency_graph: nx.DiGraph[str] = nx.DiGraph()
    dependency_graph.add_edges_from(inverter_relations)
    feedback_components = {
        frozenset(component)
        for component in nx.strongly_connected_components(dependency_graph)
        if len(component) > 1
    }
    assert feedback_components == {
        frozenset(("M", "S")),
        frozenset(("Q", "QB")),
    }
    assert all(len(component) == 2 for component in feedback_components)

    all_nets = set(subckt.ports)
    for device in devices.values():
        all_nets.update((device.pins.d, device.pins.g, device.pins.s, device.pins.b))
    assert "QI" not in all_nets


def test_real_dff_tgs_use_complementary_clock_phases() -> None:
    """The low-phase input TG and high-phase transfer TG form a positive DFF."""

    _, devices = _load_dff()
    transmission_gates = _transmission_gates(devices)
    assert set(transmission_gates) == {
        frozenset(("D", "M")),
        frozenset(("M", "Q")),
    }

    input_nmos, input_pmos = transmission_gates[frozenset(("D", "M"))]
    transfer_nmos, transfer_pmos = transmission_gates[frozenset(("M", "Q"))]

    assert (input_nmos.name, input_pmos.name) == ("MTGN0", "MTGP0")
    assert (input_nmos.pins.g, input_pmos.pins.g) == ("CKB", "CK")
    assert (transfer_nmos.name, transfer_pmos.name) == ("MTG1N0", "MTG1P0")
    assert (transfer_nmos.pins.g, transfer_pmos.pins.g) == ("CK", "CKB")

    # CK=0 samples D into M; CK=1 transfers the stored M value directly to Q.
    assert _tg_is_on(input_nmos, input_pmos, clock=0)
    assert not _tg_is_on(transfer_nmos, transfer_pmos, clock=0)
    assert not _tg_is_on(input_nmos, input_pmos, clock=1)
    assert _tg_is_on(transfer_nmos, transfer_pmos, clock=1)

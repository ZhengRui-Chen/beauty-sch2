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
from beauty_sch.cdl.connectivity import NetRole, build_bipartite_multigraph
from beauty_sch.cdl.ir import DeviceKind, MosDevice, MosPins
from beauty_sch.schematic.passes import reduce_to_fixedpoint
from beauty_sch.schematic.rules import (
    EdgePat,
    LeafPat,
    NodeConstraint,
    ParPat,
    Rule,
    SerPat,
    Var,
    find_rule_matches,
)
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


def test_rule_matches_simple_inverter() -> None:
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

    sg = build_switchgraph(build_bipartite_multigraph(subckt))
    reduced = reduce_to_fixedpoint(sg)

    a = Var("A")
    y = Var("Y")
    vdd = Var("VDD")
    vss = Var("VSS")
    inv = Rule(
        name="inv",
        node_constraints={
            "A": NodeConstraint(is_port=True),
            "Y": NodeConstraint(is_port=True),
            "VDD": NodeConstraint(net_role=NetRole.POWER.value),
            "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
        },
        edges=(
            EdgePat(u=y, v=vdd, kind="PMOS", expr=LeafPat(a)),
            EdgePat(u=y, v=vss, kind="NMOS", expr=LeafPat(a)),
        ),
    )

    matches = find_rule_matches(reduced, inv)
    assert any(
        m.bindings.get("A") == "A"
        and m.bindings.get("Y") == "Y"
        and m.bindings.get("VDD") == "VDD"
        and m.bindings.get("VSS") == "VSS"
        for m in matches
    )


def test_rule_matches_simple_nand2_core() -> None:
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

    sg = build_switchgraph(build_bipartite_multigraph(subckt))
    reduced = reduce_to_fixedpoint(sg)

    a = Var("A")
    b = Var("B")
    y = Var("Y")
    vdd = Var("VDD")
    vss = Var("VSS")
    nand2 = Rule(
        name="nand2_core",
        node_constraints={
            "A": NodeConstraint(is_port=True),
            "B": NodeConstraint(is_port=True),
            "Y": NodeConstraint(is_port=True),
            "VDD": NodeConstraint(net_role=NetRole.POWER.value),
            "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
        },
        edges=(
            EdgePat(
                u=y,
                v=vss,
                kind="NMOS",
                expr=SerPat((LeafPat(a), LeafPat(b))),
            ),
            EdgePat(
                u=y,
                v=vdd,
                kind="PMOS",
                expr=ParPat((LeafPat(a), LeafPat(b))),
            ),
        ),
    )

    matches = find_rule_matches(reduced, nand2)
    assert any(
        m.bindings.get("Y") == "Y"
        and {m.bindings.get("A"), m.bindings.get("B")} == {"A", "B"}
        for m in matches
    )


def test_rule_matches_real_and2_has_nand2_and_output_inverter() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__and2_x4.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["AND2_X4"]

    sg = build_switchgraph(build_bipartite_multigraph(subckt))
    reduced = reduce_to_fixedpoint(sg)

    a = Var("A")
    b = Var("B")
    out_int = Var("OUT_INT")
    vdd = Var("VDD")
    vss = Var("VSS")
    nand2_stage = Rule(
        name="nand2_stage",
        node_constraints={
            "A": NodeConstraint(is_port=True),
            "B": NodeConstraint(is_port=True),
            "OUT_INT": NodeConstraint(is_port=False),
            "VDD": NodeConstraint(net_role=NetRole.POWER.value),
            "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
        },
        edges=(
            EdgePat(
                u=out_int,
                v=vss,
                kind="NMOS",
                expr=SerPat((LeafPat(a), LeafPat(b))),
            ),
            EdgePat(
                u=out_int,
                v=vdd,
                kind="PMOS",
                expr=ParPat((LeafPat(a), LeafPat(b))),
            ),
        ),
    )

    inv_in = Var("INV_IN")
    out = Var("OUT")
    inv = Rule(
        name="inv_stage",
        node_constraints={
            "INV_IN": NodeConstraint(is_port=False),
            "OUT": NodeConstraint(is_port=True),
            "VDD": NodeConstraint(net_role=NetRole.POWER.value),
            "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
        },
        edges=(
            EdgePat(u=out, v=vdd, kind="PMOS", expr=LeafPat(inv_in)),
            EdgePat(u=out, v=vss, kind="NMOS", expr=LeafPat(inv_in)),
        ),
    )

    nand_matches = find_rule_matches(reduced, nand2_stage)
    assert any(
        {m.bindings.get("A"), m.bindings.get("B")} == {"A", "B"} for m in nand_matches
    )

    inv_matches = find_rule_matches(reduced, inv)
    assert any(
        m.bindings.get("OUT") == "Y" and m.bindings.get("INV_IN") == "ny"
        for m in inv_matches
    )

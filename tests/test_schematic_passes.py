from __future__ import annotations

from pathlib import Path

import networkx as nx

from beauty_sch.cdl import (
    CdlDeviceMapping,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    PinRole,
    parse_cdl_file,
)
from beauty_sch.cdl.connectivity import build_bipartite_multigraph
from beauty_sch.cdl.ir import DeviceKind, MosDevice, MosPins, Subckt
from beauty_sch.schematic import (
    LeafExpr,
    ParExpr,
    SerExpr,
    build_switchgraph,
    pass_merge,
    pass_par,
    pass_ser,
)


def _single_edge_attrs(g: nx.MultiGraph[str], u: str, v: str) -> dict[str, object]:
    data = g.get_edge_data(u, v)
    assert data is not None
    assert len(data) == 1
    return dict(next(iter(data.values())))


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


def test_pass_merge_merges_identical_leaf_edges() -> None:
    subckt = Subckt(
        name="T",
        ports=["A", "OUT", "VSS"],
        devices=[
            MosDevice(
                name="M1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="VSS", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M2",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )
    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    result = pass_merge(sg)
    assert result.merges == 1

    attrs = _single_edge_attrs(result.graph.graph, "OUT", "VSS")
    assert attrs["kind"] == "NMOS"
    assert attrs["body"] == "VSS"
    assert attrs["gate"] == "A"
    assert attrs["phys_mult"] == 2
    assert attrs["instances"] == ("M1", "M2")
    assert attrs["expr"] == LeafExpr(gate="A")


def test_pass_par_merges_parallel_edges_with_distinct_gates() -> None:
    subckt = Subckt(
        name="T",
        ports=["A", "B", "OUT", "VSS"],
        devices=[
            MosDevice(
                name="M1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="VSS", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M2",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )
    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    result = pass_par(sg)
    assert result.merges == 1

    attrs = _single_edge_attrs(result.graph.graph, "OUT", "VSS")
    assert attrs["kind"] == "NMOS"
    assert attrs["body"] == "VSS"
    assert attrs["gate"] is None
    assert attrs["phys_mult"] is None
    assert attrs["instances"] == ("M1", "M2")

    expr = attrs["expr"]
    assert isinstance(expr, ParExpr)
    assert {t.expr for t in expr.terms} == {LeafExpr(gate="A"), LeafExpr(gate="B")}
    assert all(t.mult == 1 for t in expr.terms)


def test_pass_ser_merges_series_edges_through_diffusion_only_net() -> None:
    subckt = Subckt(
        name="T",
        ports=["A", "B", "OUT", "VSS"],
        devices=[
            MosDevice(
                name="M1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="MID", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M2",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="MID", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )
    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    result = pass_ser(sg)
    assert result.merges == 1

    attrs = _single_edge_attrs(result.graph.graph, "OUT", "VSS")
    assert attrs["kind"] == "NMOS"
    assert attrs["body"] == "VSS"
    assert attrs["gate"] is None
    assert attrs["instances"] == ("M1", "M2")
    assert attrs["internal_nets"] == ("MID",)

    expr = attrs["expr"]
    assert isinstance(expr, SerExpr)
    assert set(expr.terms) == {LeafExpr(gate="A"), LeafExpr(gate="B")}


def test_ser_then_par_collapses_repeated_series_branches() -> None:
    subckt = Subckt(
        name="T",
        ports=["A", "B", "OUT", "VSS"],
        devices=[
            MosDevice(
                name="M1",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="MID1", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M2",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="MID1", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M3",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="OUT", g="A", s="MID2", b="VSS"),
                model="nfet",
            ),
            MosDevice(
                name="M4",
                kind=DeviceKind.NMOS,
                pins=MosPins(d="MID2", g="B", s="VSS", b="VSS"),
                model="nfet",
            ),
        ],
    )
    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    after_ser = pass_ser(sg).graph
    assert after_ser.graph.number_of_edges("OUT", "VSS") == 2

    after_par = pass_par(after_ser).graph
    attrs = _single_edge_attrs(after_par.graph, "OUT", "VSS")
    assert attrs["internal_nets"] == ("MID1", "MID2")

    expr = attrs["expr"]
    assert isinstance(expr, ParExpr)
    assert len(expr.terms) == 1
    assert expr.terms[0].mult == 2
    assert isinstance(expr.terms[0].expr, SerExpr)


def test_real_cdl_and2_x8_ser_then_par_collapses_series_branches() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__and2_x4.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["AND2_X4"]

    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    after_ser = pass_ser(sg).graph
    assert after_ser.graph.number_of_edges("ny", "VSS") == 1
    after_par = pass_par(after_ser).graph
    attrs = _single_edge_attrs(after_par.graph, "ny", "VSS")
    assert attrs["internal_nets"] == ("n0",)

    expr = attrs["expr"]
    assert isinstance(expr, SerExpr)
    assert set(expr.terms) == {LeafExpr(gate="A"), LeafExpr(gate="B")}


def test_real_cdl_and4_x8_ser_par_ser_collapses_diffusion_chain() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__and4_x8.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["AND4_X8"]

    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)

    after_ser = pass_ser(sg).graph
    assert after_ser.graph.number_of_edges("ny", "VSS") == 1

    after_par = pass_par(after_ser).graph
    attrs = _single_edge_attrs(after_par.graph, "ny", "VSS")
    assert attrs["internal_nets"] == ("n1", "n2", "n3")

    expr = attrs["expr"]
    assert isinstance(expr, SerExpr)
    assert set(expr.terms) == {
        LeafExpr(gate="A"),
        LeafExpr(gate="B"),
        LeafExpr(gate="C"),
        LeafExpr(gate="D"),
    }

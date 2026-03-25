from __future__ import annotations

from pathlib import Path

from beauty_sch.cdl import (
    CdlDeviceMapping,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    NetRole,
    PinRole,
    parse_cdl_file,
)
from beauty_sch.cdl.connectivity import build_bipartite_multigraph
from beauty_sch.cdl.ir import DeviceKind
from beauty_sch.schematic import (
    EdgePat,
    LeafPat,
    NodeConstraint,
    Rule,
    Var,
    build_switchgraph,
    find_rule_matches,
    reduce_to_fixedpoint,
)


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


def test_real_dff_inv_and_tg_stats() -> None:
    path = Path("tests/fixtures/cdl/valid/generic_cells__dffq_x1.cdl")
    netlist = parse_cdl_file(path, mapping=_nfet_pfet_mapping())
    subckt = netlist.subckts["DFFQ_X1"]

    bipartite = build_bipartite_multigraph(subckt)
    sg = build_switchgraph(bipartite)
    reduced = reduce_to_fixedpoint(sg)

    # INV: (Y -VDD) PMOS + (Y -VSS) NMOS with the same gate net A.
    a = Var("A")
    y = Var("Y")
    vdd = Var("VDD")
    vss = Var("VSS")
    inv_rule = Rule(
        name="inv",
        node_constraints={
            "VDD": NodeConstraint(net_role=NetRole.POWER.value),
            "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
        },
        edges=(
            EdgePat(u=y, v=vdd, kind="PMOS", expr=LeafPat(a)),
            EdgePat(u=y, v=vss, kind="NMOS", expr=LeafPat(a)),
        ),
    )

    # TG: NMOS + PMOS in parallel between the same diffusion endpoints.
    # (We do not require complementary gates here.)
    x = Var("X")
    z = Var("Z")
    en = Var("EN")
    enb = Var("ENB")
    tg_rule = Rule(
        name="tg",
        node_constraints={
            "X": NodeConstraint(net_role=NetRole.SIGNAL.value),
            "Z": NodeConstraint(net_role=NetRole.SIGNAL.value),
        },
        edges=(
            EdgePat(u=x, v=z, kind="NMOS", expr=LeafPat(en)),
            EdgePat(u=x, v=z, kind="PMOS", expr=LeafPat(enb)),
        ),
    )

    inv_matches = find_rule_matches(reduced, inv_rule)
    tg_matches = find_rule_matches(reduced, tg_rule)

    inv_pairs = sorted(
        {(m.bindings["Y"], m.bindings["A"]) for m in inv_matches}, key=lambda p: p[0]
    )
    tg_pairs = sorted(
        {(m.bindings["X"], m.bindings["Z"]) for m in tg_matches}, key=lambda p: p[0]
    )

    device_count = len(subckt.devices)
    port_count = len(subckt.ports)
    bipartite_nodes = bipartite.number_of_nodes()
    bipartite_edges = bipartite.number_of_edges()
    switchgraph_nodes = sg.graph.number_of_nodes()
    switchgraph_edges = sg.graph.number_of_edges()
    reduced_nodes = reduced.graph.number_of_nodes()
    reduced_edges = reduced.graph.number_of_edges()

    print(
        "\n".join(
            [
                f"[DFF] {subckt.name}: devices={device_count} ports={port_count}",
                f"[DFF] bipartite: nodes={bipartite_nodes} edges={bipartite_edges}",
                f"[DFF] sg: nodes={switchgraph_nodes} edges={switchgraph_edges}",
                f"[DFF] reduced: nodes={reduced_nodes} edges={reduced_edges}",
                f"[DFF] INV matches={len(inv_matches)} unique={len(inv_pairs)}",
                f"[DFF] TG matches={len(tg_matches)} unique={len(tg_pairs)}",
                f"[DFF] INV samples={inv_pairs[:8]}",
                f"[DFF] TG samples={tg_pairs[:8]}",
            ]
        )
    )

    # Sanity: a DFF contains multiple inverters (clock buffers, storage, output).
    assert len(inv_matches) >= 3

    # This DFF implementation contains at least two transmission gates.
    assert len(tg_matches) >= 2

    # Ensure we don't double-count undirected endpoint swaps for TG.
    assert all(m.bindings["X"] <= m.bindings["Z"] for m in tg_matches)

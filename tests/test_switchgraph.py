from __future__ import annotations

import networkx as nx

from beauty_sch.cdl.connectivity import BipartiteNodeId, build_bipartite_multigraph
from beauty_sch.cdl.ir import DeviceKind, MosDevice, MosPins, Subckt
from beauty_sch.schematic import build_switchgraph


def _edge_attrs(
    graph: nx.MultiGraph[str], u: str, v: str, *, key: str
) -> dict[str, object]:
    data = graph.get_edge_data(u, v)
    assert data is not None
    attrs = data.get(key)
    assert attrs is not None
    return dict(attrs)


def test_build_switchgraph_mos_edges_and_net_metadata() -> None:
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

    sw = build_switchgraph(bipartite)
    g = sw.graph

    assert isinstance(g, nx.MultiGraph)
    assert set(g.nodes) >= {"A", "B", "OUT", "MID", "VSS"}

    # Net metadata is copied/derived onto nodes.
    assert g.nodes["OUT"]["is_port"] is True
    assert g.nodes["MID"]["is_port"] is False
    assert g.nodes["VSS"]["net_role"] == "GROUND"

    assert g.nodes["MID"]["ds_pin_count"] == 2
    assert g.nodes["MID"]["g_pin_count"] == 0
    assert g.nodes["MID"]["diffusion_only"] is True

    assert g.nodes["A"]["g_pin_count"] == 1
    assert g.nodes["A"]["diffusion_only"] is False

    # MOS devices become D/S edges, with G/B as attributes.
    assert g.number_of_edges() == 2

    m1 = _edge_attrs(g, "OUT", "MID", key="M1")
    assert m1["kind"] == "NMOS"
    assert m1["model"] is None
    assert m1["gate"] == "A"
    assert m1["body"] == "VSS"
    assert m1["instances"] == ("M1",)
    assert m1["phys_mult"] == 1

    m2 = _edge_attrs(g, "MID", "VSS", key="M2")
    assert m2["gate"] == "B"


def test_build_switchgraph_requires_bipartite_structure() -> None:
    bad: nx.MultiGraph[BipartiteNodeId] = nx.MultiGraph()
    bad.add_node(("net", "A"), node_type="net", is_port=True)
    bad.add_node(("net", "B"), node_type="net", is_port=True)
    bad.add_edge(("net", "A"), ("net", "B"), key="x", terminal="d")

    from beauty_sch.schematic.switchgraph import SwitchGraphError, build_switchgraph

    try:
        build_switchgraph(bad)
    except SwitchGraphError:
        pass
    else:
        raise AssertionError("Expected SwitchGraphError")

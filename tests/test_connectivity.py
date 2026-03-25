from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    ModelDef,
    NetRole,
    NetRoleRules,
    PinRole,
    bipartite_multigraph_to_dot,
    bipartite_multigraph_to_pydot,
    build_bipartite_multigraph,
    build_connectivity,
    build_net_to_pins,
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


def test_build_net_to_pins_inv() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    M2 Y A VDD VDD pch w=2u l=60n
    D1 Y VSS dio area=1
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    net_to_pins = build_net_to_pins(subckt)

    assert set(net_to_pins) >= {"A", "Y", "VDD", "VSS"}
    assert {(p.device, p.terminal) for p in net_to_pins["A"]} == {
        ("M1", "g"),
        ("M2", "g"),
    }
    assert {(p.device, p.terminal) for p in net_to_pins["Y"]} == {
        ("M1", "d"),
        ("M2", "d"),
        ("D1", "a"),
    }
    assert {(p.device, p.terminal) for p in net_to_pins["VDD"]} == {
        ("M2", "s"),
        ("M2", "b"),
    }
    assert {(p.device, p.terminal) for p in net_to_pins["VSS"]} == {
        ("M1", "s"),
        ("M1", "b"),
        ("D1", "c"),
    }


def test_build_connectivity_device_to_nets_inv() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    M2 Y A VDD VDD pch w=2u l=60n
    D1 Y VSS dio area=1
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    conn = build_connectivity(subckt)

    assert conn.ports == ("A", "Y", "VDD", "VSS")
    assert conn.device_to_nets["M1"] == {"d": "Y", "g": "A", "s": "VSS", "b": "VSS"}
    assert conn.device_to_nets["M2"] == {"d": "Y", "g": "A", "s": "VDD", "b": "VDD"}
    assert conn.device_to_nets["D1"] == {"a": "Y", "c": "VSS"}


def test_build_bipartite_multigraph_has_parallel_edges() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    graph = build_bipartite_multigraph(subckt)

    assert ("device", "M1") in graph
    assert ("net", "VSS") in graph
    assert graph.nodes[("net", "VSS")]["is_port"] is True
    assert graph.nodes[("net", "VSS")]["net_role"] == NetRole.GROUND.value
    assert graph.nodes[("device", "M1")]["kind"] == DeviceKind.NMOS.value
    assert graph.number_of_edges(("device", "M1"), ("net", "VSS")) == 2
    assert graph[("device", "M1")][("net", "VSS")]["s"]["terminal"] == "s"
    assert graph[("device", "M1")][("net", "VSS")]["b"]["terminal"] == "b"


def test_bipartite_multigraph_to_dot_contains_terminal_labels() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    graph = build_bipartite_multigraph(subckt)
    dot = bipartite_multigraph_to_dot(graph, graph_name="INV")

    assert "graph INV" in dot
    assert "device__M1" in dot
    assert "net__VSS" in dot
    assert "label=s" in dot
    assert "label=b" in dot


def test_bipartite_multigraph_to_pydot_smoke() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    graph = build_bipartite_multigraph(subckt)
    dot = bipartite_multigraph_to_pydot(graph, graph_name="INV")

    assert dot.get_name() == "INV"


def test_bipartite_multigraph_to_dot_nand2_regression() -> None:
    text = """
    .SUBCKT NAND2 A1 A2 ZN VDD VSS
    MU1-M_u4 XU1-net6 A2 VSS VSS nch w=0.195u l=0.06u
    MU1-M_u3 ZN A1 XU1-net6 VSS nch w=0.195u l=0.06u
    MU1-M_u2 ZN A2 VDD VDD pch w=0.195u l=0.06u
    MU1-M_u1 ZN A1 VDD VDD pch w=0.195u l=0.06u
    .ENDS NAND2
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["NAND2"]

    graph = build_bipartite_multigraph(subckt)
    dot = bipartite_multigraph_to_dot(graph, graph_name="NAND2")
    assert "graph NAND2" in dot
    assert "device__MU1_2d_M_u4" in dot
    assert "device__MU1_2d_M_u1" in dot
    assert "net__ZN" in dot
    assert "net__A1" in dot


def test_inject_net_roles_inv() -> None:
    text = """
    .SUBCKT INV A Y VDD VSS
    M1 Y A VSS VSS nch w=1u l=60n
    M2 Y A VDD VDD pch w=2u l=60n
    D1 Y VSS dio area=1
    .ENDS INV
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV"]

    graph = build_bipartite_multigraph(subckt)

    assert graph.nodes[("net", "VDD")]["net_role"] == NetRole.POWER.value
    assert graph.nodes[("net", "VSS")]["net_role"] == NetRole.GROUND.value
    assert graph.nodes[("net", "A")]["net_role"] == NetRole.SIGNAL.value
    assert graph.nodes[("net", "Y")]["net_role"] == NetRole.SIGNAL.value


def test_inject_net_roles_user_defined_names() -> None:
    text = """
    .SUBCKT INV2 A Y SUP RET
    M1 Y A RET RET nch w=1u l=60n
    M2 Y A SUP SUP pch w=2u l=60n
    .ENDS INV2
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["INV2"]

    graph_default = build_bipartite_multigraph(subckt)
    assert graph_default.nodes[("net", "SUP")]["net_role"] == NetRole.SIGNAL.value
    assert graph_default.nodes[("net", "RET")]["net_role"] == NetRole.SIGNAL.value

    graph_user = build_bipartite_multigraph(
        subckt,
        net_role_rules=NetRoleRules(power_nets=("SUP",), ground_nets=("RET",)),
    )
    assert graph_user.nodes[("net", "SUP")]["net_role"] == NetRole.POWER.value
    assert graph_user.nodes[("net", "RET")]["net_role"] == NetRole.GROUND.value


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz 'dot' not installed")
def test_bipartite_multigraph_to_png_artifact(tmp_path: Path) -> None:
    text = """
    .SUBCKT NAND2 A1 A2 ZN VDD VSS
    MU1-M_u4 XU1-net6 A2 VSS VSS nch w=0.195u l=0.06u
    MU1-M_u3 ZN A1 XU1-net6 VSS nch w=0.195u l=0.06u
    MU1-M_u2 ZN A2 VDD VDD pch w=0.195u l=0.06u
    MU1-M_u1 ZN A1 VDD VDD pch w=0.195u l=0.06u
    .ENDS NAND2
    """
    netlist = parse_cdl_text(text, mapping=_mapping(), source=Path("demo.cdl"))
    subckt = netlist.subckts["NAND2"]

    graph = build_bipartite_multigraph(subckt)
    dot = bipartite_multigraph_to_pydot(graph, graph_name="NAND2")

    output_path = tmp_path / "nand2.png"
    assert dot.write(str(output_path), format="png") is True
    assert output_path.exists()

    artifacts_dir = os.environ.get("BEAUTY_SCH_TEST_ARTIFACTS_DIR")
    if artifacts_dir:
        dest = Path(artifacts_dir) / output_path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, dest)

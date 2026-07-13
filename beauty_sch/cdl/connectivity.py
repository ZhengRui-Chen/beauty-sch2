"""Connectivity helpers for the flat CDL IR.

The parser emits devices with pin *names* (nets). This module derives explicit
connectivity structures (net -> device terminals) from the IR.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import networkx as nx
import pydot

from beauty_sch.cdl.ir import Device, DeviceKind, DiodeDevice, MosDevice, Subckt


@dataclass(frozen=True, slots=True)
class PinRef:
    """A reference to a device terminal connected to a net."""

    device: str
    kind: DeviceKind
    terminal: str


@dataclass(slots=True)
class Connectivity:
    """Derived connectivity for a flat `Subckt`.

    This is a bipartite view between devices and nets:
    - `net_to_pins`: net -> list of connected device terminals
    - `device_to_nets`: device -> terminal -> net
    """

    ports: tuple[str, ...]
    net_to_pins: dict[str, list[PinRef]]
    device_to_nets: dict[str, dict[str, str]]


type BipartiteNodeId = tuple[str, str]


class NetRole(StrEnum):
    """Inferred semantic role for a net in a cell-level netlist graph."""

    SIGNAL = "SIGNAL"
    POWER = "POWER"
    GROUND = "GROUND"


@dataclass(frozen=True, slots=True)
class NetRoleRules:
    """Configuration for inferring power/ground nets.

    By default, inference is conservative:
    - Only identifies POWER/GROUND by exact net-name matches.
    - All other nets are SIGNAL.
    """

    power_nets: tuple[str, ...] = (
        "VDD",
        "VCC",
        "VPWR",
        "PWR",
        "VDDIO",
        "VDDA",
        "VDDD",
        "VBAT",
        "VPP",
        "VNW",
    )
    ground_nets: tuple[str, ...] = (
        "0",
        "VSS",
        "GND",
        "VGND",
        "VSSA",
        "VSSD",
        "VSSIO",
        "VPW",
    )


def build_bipartite_multigraph(
    subckt: Subckt, *, net_role_rules: NetRoleRules | None = None
) -> nx.MultiGraph[BipartiteNodeId]:
    """Build a NetworkX bipartite multigraph from a `Subckt`.

    Representation:
        - Nodes are tagged tuples to avoid name collisions:
          - device node: ``("device", "<inst_name>")``
          - net node: ``("net", "<net_name>")``
        - Edges connect device nodes to net nodes, with attributes:
          - `terminal`: terminal label (e.g. ``"d"``/``"g"``/``"s"``/``"b"``)
        - MultiGraph is used because a single device may connect to the same net
          via multiple terminals (e.g. MOS ``s`` and ``b`` tied together).
    """

    connectivity = build_connectivity(subckt)
    graph: nx.MultiGraph[BipartiteNodeId] = nx.MultiGraph()

    for device in subckt.devices:
        graph.add_node(
            ("device", device.name),
            node_type="device",
            bipartite="device",
            kind=device.kind.value,
        )

    ports = set(connectivity.ports)
    for net in connectivity.net_to_pins:
        graph.add_node(
            ("net", net),
            node_type="net",
            bipartite="net",
            is_port=net in ports,
        )

    for net, pins in connectivity.net_to_pins.items():
        net_node: BipartiteNodeId = ("net", net)
        for pin in pins:
            device_node: BipartiteNodeId = ("device", pin.device)
            graph.add_edge(
                device_node,
                net_node,
                key=pin.terminal,
                terminal=pin.terminal,
            )

    inject_net_roles(graph, rules=net_role_rules)
    return graph


def bipartite_multigraph_to_dot(
    graph: nx.MultiGraph[BipartiteNodeId], *, graph_name: str = "subckt"
) -> str:
    """Serialize a bipartite netlist graph to Graphviz DOT."""

    return bipartite_multigraph_to_pydot(graph, graph_name=graph_name).to_string()


def bipartite_multigraph_to_pydot(
    graph: nx.MultiGraph[BipartiteNodeId],
    *,
    graph_name: str = "subckt",
    style_by_net_role: bool = False,
) -> pydot.Dot:
    """Convert a bipartite netlist graph to a `pydot.Dot`.

    This is convenient if you want to call `Dot.write_png(...)` / `Dot.write_svg(...)`.
    """

    dot = pydot.Dot(graph_name=graph_name, graph_type="graph", rankdir="LR")

    for node_id in sorted(graph.nodes, key=lambda n: (n[0], n[1])):
        attrs = graph.nodes[node_id]
        node_type = attrs.get("node_type")
        if node_type == "device":
            shape = "box"
            fillcolor = "lightblue"
            label = node_id[1]
        elif node_type == "net":
            shape = "ellipse"
            label = node_id[1]
            net_role = attrs.get("net_role")
            if style_by_net_role and isinstance(net_role, str):
                if net_role == NetRole.POWER.value:
                    fillcolor = "tomato"
                elif net_role == NetRole.GROUND.value:
                    fillcolor = "gray20"
                else:
                    fillcolor = "orange" if attrs.get("is_port") else "lightgray"
            else:
                fillcolor = "orange" if attrs.get("is_port") else "lightgray"
        else:
            shape = "oval"
            fillcolor = "white"
            label = f"{node_id[0]}:{node_id[1]}"

        dot.add_node(
            pydot.Node(
                _dot_node_name(node_id),
                label=label,
                shape=shape,
                style="filled",
                fillcolor=fillcolor,
                fontcolor="white" if fillcolor == "gray20" else "black",
            )
        )

    for u, v, edge_key in sorted(
        graph.edges(keys=True), key=lambda e: (e[0], e[1], str(e[2]))
    ):
        edge_attrs = graph[u][v][edge_key]
        terminal = edge_attrs.get("terminal")
        dot.add_edge(
            pydot.Edge(
                _dot_node_name(u),
                _dot_node_name(v),
                label=terminal if isinstance(terminal, str) else "",
            )
        )

    return dot


def _dot_node_name(node_id: BipartiteNodeId) -> str:
    # Avoid ':' because Graphviz interprets it as `node:port` and will merge
    # different nodes into the same base node name (e.g. "device").
    return f"{node_id[0]}__{_dot_id_escape(node_id[1])}"


def _dot_id_escape(text: str) -> str:
    """Escape arbitrary text into a DOT-safe identifier fragment.

    The output only contains ASCII letters/digits/underscore, making it safe to
    use as a node identifier without triggering special DOT parsing rules.
    """

    parts: list[str] = []
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            parts.append(ch)
        else:
            parts.append(f"_{ord(ch):x}_")
    return "".join(parts)


def build_connectivity(subckt: Subckt) -> Connectivity:
    """Derive a `Connectivity` view from a `Subckt`.

    Notes:
        - Port nets are always present in `net_to_pins` (even if unconnected).
        - Ordering is stable: devices in source order; terminals in canonical
          order (MOS: d/g/s/b, diode: a/c).
    """

    net_to_pins: dict[str, list[PinRef]] = {port: [] for port in subckt.ports}
    device_to_nets: dict[str, dict[str, str]] = {}

    for device in subckt.devices:
        if device.name in device_to_nets:
            raise ValueError(f"Duplicate device name '{device.name}' in .subckt")

        terminal_to_net: dict[str, str] = {}
        for terminal, net in _iter_terminal_nets(device):
            terminal_to_net[terminal] = net
            net_to_pins.setdefault(net, []).append(
                PinRef(device=device.name, kind=device.kind, terminal=terminal)
            )

        device_to_nets[device.name] = terminal_to_net

    return Connectivity(
        ports=tuple(subckt.ports),
        net_to_pins=net_to_pins,
        device_to_nets=device_to_nets,
    )


def build_net_to_pins(subckt: Subckt) -> dict[str, list[PinRef]]:
    """Build a mapping of `net_name -> connected device terminals`.

    Notes:
        - Port nets are always present as keys (even if unconnected).
        - The returned lists are in stable source order: device order, then pin
          order within each device (MOS: d/g/s/b, diode: a/c).
    """

    return build_connectivity(subckt).net_to_pins


def _iter_terminal_nets(device: Device) -> list[tuple[str, str]]:
    if isinstance(device, MosDevice):
        return [
            ("d", device.pins.d),
            ("g", device.pins.g),
            ("s", device.pins.s),
            ("b", device.pins.b),
        ]
    if isinstance(device, DiodeDevice):
        return [("a", device.pins.a), ("c", device.pins.c)]
    raise AssertionError(f"Unhandled device type: {type(device)!r}")


def inject_net_roles(
    graph: nx.MultiGraph[BipartiteNodeId],
    *,
    rules: NetRoleRules | None = None,
) -> None:
    """Infer and attach net role attributes to net nodes in `graph`.

    Net nodes get attributes:
        - `net_role`: one of `NetRole` string values
    """

    resolved_rules = rules or NetRoleRules()
    power_nets = {name.strip().casefold() for name in resolved_rules.power_nets}
    ground_nets = {name.strip().casefold() for name in resolved_rules.ground_nets}

    for node_id, attrs in graph.nodes.items():
        if attrs.get("node_type") != "net":
            continue

        net = node_id[1]
        key = net.strip().casefold()
        if key in ground_nets:
            role = NetRole.GROUND
        elif key in power_nets:
            role = NetRole.POWER
        else:
            role = NetRole.SIGNAL

        attrs["net_role"] = role.value

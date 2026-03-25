"""Net-level "switch" graph derived from a bipartite netlist graph.

The CDL connectivity layer builds a bipartite graph (devices <-> nets). For many
schematic/layout tasks we instead want a *net-level* graph where each MOSFET is
represented as a single edge between its diffusion terminals (D/S), while its
gate/body connections remain as *edge attributes*.

This representation is convenient for:
- Series/parallel reductions based on diffusion connectivity.
- Macro-block recognition (e.g. transmission gate, stacks, forks).
- Building a high-level layout graph for top-level rendering.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from beauty_sch.cdl.connectivity import BipartiteNodeId
from beauty_sch.errors import BeautySchError
from beauty_sch.schematic.expr import LeafExpr

type NetName = str


class SwitchGraphError(BeautySchError):
    """Raised when a SwitchGraph cannot be built from the provided input graph."""


@dataclass(frozen=True, slots=True)
class SwitchGraph:
    """A net-level MultiGraph where MOS devices are edges between D/S nets.

    Nodes:
        - Node IDs are net names (plain strings).
        - Node attributes include port/role metadata copied from the bipartite
          graph and pin-usage counts derived from the original netlist.

    Edges (MOS only):
        - Connect drain/source nets (undirected).
        - Store `gate` and `body` net names as edge attributes.
        - Store `expr` as a structural label (`LeafExpr` initially).
        - Preserve source instance name via `instances=(...)` (initially a
          single-element tuple).
    """

    graph: nx.MultiGraph[NetName]

    @classmethod
    def from_bipartite(
        cls,
        graph: nx.MultiGraph[BipartiteNodeId],
        *,
        only_kinds: set[str] | None = None,
    ) -> SwitchGraph:
        """Build a `SwitchGraph` from a bipartite netlist MultiGraph.

        Args:
            graph: Bipartite MultiGraph with nodes `("device", name)` and
                `("net", name)` as produced by
                `beauty_sch.cdl.connectivity.build_bipartite_multigraph`.
            only_kinds: Device `kind` strings to include as switch edges.
                Defaults to `{"NMOS", "PMOS"}`.

        Returns:
            A `SwitchGraph` whose nodes are net names and whose edges represent
            MOS devices.
        """

        resolved_only_kinds = only_kinds or {"NMOS", "PMOS"}
        _validate_bipartite_graph(graph)

        out: nx.MultiGraph[NetName] = nx.MultiGraph()
        out.graph.update(graph.graph)

        net_usage = _derive_net_pin_usage(graph)

        # Add all net nodes up-front so edge endpoints and referenced gate/body
        # nets always exist as nodes.
        for node_id, attrs in graph.nodes.items():
            if attrs.get("node_type") != "net":
                continue
            net = node_id[1]
            usage = net_usage.get(net)
            if usage is None:
                raise SwitchGraphError(f"Missing net usage for net {net!r}")
            ds_pins, g_pins, b_pins, other_pins = usage
            out.add_node(
                net,
                node_type="net",
                is_port=attrs.get("is_port") is True,
                net_role=attrs.get("net_role"),
                ds_pin_count=ds_pins,
                g_pin_count=g_pins,
                b_pin_count=b_pins,
                other_pin_count=other_pins,
                diffusion_only=(g_pins == 0 and b_pins == 0 and other_pins == 0),
            )

        device_nodes: list[BipartiteNodeId] = [
            node_id
            for node_id, attrs in graph.nodes.items()
            if attrs.get("node_type") == "device"
        ]
        device_nodes.sort(key=lambda n: n[1])

        for device_node in device_nodes:
            attrs = graph.nodes[device_node]
            kind = attrs.get("kind")
            if not isinstance(kind, str):
                raise SwitchGraphError(
                    f"Device node {device_node!r} missing 'kind' attribute"
                )
            model_attr = attrs.get("model")
            model = model_attr if isinstance(model_attr, str) else None
            if kind not in resolved_only_kinds:
                continue

            terminal_to_net = _terminal_to_net(graph, device_node)
            required = ("d", "g", "s", "b")
            missing = [t for t in required if t not in terminal_to_net]
            if missing:
                raise SwitchGraphError(
                    f"Device node {device_node!r} missing terminals: {missing}"
                )

            d_net = terminal_to_net["d"]
            s_net = terminal_to_net["s"]
            g_net = terminal_to_net["g"]
            b_net = terminal_to_net["b"]

            for ref_net in (d_net, s_net, g_net, b_net):
                if ref_net not in out.nodes:
                    raise SwitchGraphError(
                        f"Missing net node {ref_net!r} referenced by device "
                        f"{device_node[1]!r}"
                    )

            inst = device_node[1]
            out.add_edge(
                d_net,
                s_net,
                key=inst,
                kind=kind,
                model=model,
                gate=g_net,
                body=b_net,
                d_net=d_net,
                s_net=s_net,
                expr=LeafExpr(gate=g_net),
                instances=(inst,),
                phys_mult=1,
                internal_nets=(),
            )

        return cls(graph=out)


def build_switchgraph(
    graph: nx.MultiGraph[BipartiteNodeId],
    *,
    only_kinds: set[str] | None = None,
) -> SwitchGraph:
    """Convenience wrapper for `SwitchGraph.from_bipartite`."""

    return SwitchGraph.from_bipartite(graph, only_kinds=only_kinds)


def _derive_net_pin_usage(
    graph: nx.MultiGraph[BipartiteNodeId],
) -> dict[NetName, tuple[int, int, int, int]]:
    """Return per-net pin usage counts: (ds, g, b, other)."""

    usage: dict[NetName, list[int]] = {}
    for node_id, attrs in graph.nodes.items():
        if attrs.get("node_type") == "net":
            usage[node_id[1]] = [0, 0, 0, 0]

    for u, v, edge_attrs in graph.edges(data=True):
        u_is_net = u[0] == "net"
        v_is_net = v[0] == "net"
        if u_is_net == v_is_net:
            raise SwitchGraphError(f"Expected bipartite edge, got {u!r} <-> {v!r}")

        net_node = u if u_is_net else v
        dev_node = v if u_is_net else u

        net_name = net_node[1]
        counters = usage.get(net_name)
        if counters is None:
            raise SwitchGraphError(f"Edge references unknown net node: {net_node!r}")

        terminal = edge_attrs.get("terminal")
        if not isinstance(terminal, str):
            raise SwitchGraphError(
                f"Edge {dev_node!r}->{net_node!r} missing 'terminal' attribute"
            )

        dev_kind = graph.nodes[dev_node].get("kind")
        is_mos = isinstance(dev_kind, str) and dev_kind in {"NMOS", "PMOS"}

        if is_mos:
            if terminal in {"d", "s"}:
                counters[0] += 1
            elif terminal == "g":
                counters[1] += 1
            elif terminal == "b":
                counters[2] += 1
            else:
                counters[3] += 1
        else:
            counters[3] += 1

    return {net: (c[0], c[1], c[2], c[3]) for net, c in usage.items()}


def _terminal_to_net(
    graph: nx.MultiGraph[BipartiteNodeId], device_node: BipartiteNodeId
) -> dict[str, str]:
    terminal_to_net: dict[str, str] = {}
    for neighbor, keydict in graph[device_node].items():
        if neighbor[0] != "net":
            raise SwitchGraphError(f"Expected a net node, got {neighbor!r}")
        for edge_attrs in keydict.values():
            terminal = edge_attrs.get("terminal")
            if not isinstance(terminal, str):
                raise SwitchGraphError(
                    f"Edge {device_node!r}->{neighbor!r} missing 'terminal' attribute"
                )
            net = neighbor[1]
            existing = terminal_to_net.get(terminal)
            if existing is not None and existing != net:
                raise SwitchGraphError(
                    f"Device {device_node[1]!r} has multiple nets for terminal "
                    f"{terminal!r}: {existing!r} and {net!r}"
                )
            terminal_to_net[terminal] = net
    return terminal_to_net


def _validate_bipartite_graph(graph: nx.MultiGraph[BipartiteNodeId]) -> None:
    if not isinstance(graph, nx.MultiGraph):
        raise SwitchGraphError(f"Expected nx.MultiGraph, got {type(graph)!r}")

    for node_id, attrs in graph.nodes.items():
        if not (isinstance(node_id, tuple) and len(node_id) == 2):
            raise SwitchGraphError(f"Unexpected node id: {node_id!r}")
        node_type = attrs.get("node_type")
        if node_type not in {"device", "net"}:
            raise SwitchGraphError(
                f"Node {node_id!r} missing/invalid 'node_type': {node_type!r}"
            )

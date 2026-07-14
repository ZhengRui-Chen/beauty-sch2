"""Series-parallel decomposition for complementary CMOS diffusion networks.

The partition stage intentionally keeps an unrecognized complementary gate as
one electrical block.  This module supplies a second, purely structural view
inside that block: transistors are edges, diffusion nets are vertices, and a
two-terminal pull-up or pull-down network is decomposed into series and
parallel compositions.  Placers may use the result without changing the CDL
connectivity or inventing a Boolean function.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import Primitive, SchematicProblem


@dataclass(frozen=True, slots=True)
class DiffusionLeaf:
    """One transistor directed from the local network source to its sink."""

    device: str
    start_net: str
    end_net: str

    @property
    def width(self) -> int:
        """Return the intrinsic horizontal lane count."""

        return 1

    @property
    def height(self) -> int:
        """Return the intrinsic series depth."""

        return 1


@dataclass(frozen=True, slots=True)
class DiffusionSeries:
    """A top-to-bottom sequence of diffusion sub-networks."""

    children: tuple[DiffusionTopology, ...]

    @property
    def width(self) -> int:
        """Return the widest child lane count."""

        return max(child.width for child in self.children)

    @property
    def height(self) -> int:
        """Return the summed series depth."""

        return sum(child.height for child in self.children)


@dataclass(frozen=True, slots=True)
class DiffusionParallel:
    """A left-to-right set of electrically parallel sub-networks."""

    children: tuple[DiffusionTopology, ...]

    @property
    def width(self) -> int:
        """Return the summed branch lane count."""

        return sum(child.width for child in self.children)

    @property
    def height(self) -> int:
        """Return the deepest parallel branch."""

        return max(child.height for child in self.children)


type DiffusionTopology = DiffusionLeaf | DiffusionSeries | DiffusionParallel


@dataclass(frozen=True, slots=True)
class DiffusionNetwork:
    """One complete pull-up or pull-down network for a CMOS output."""

    kind: DeviceKind
    source_net: str
    target_net: str
    topology: DiffusionTopology

    @property
    def width(self) -> int:
        """Return the number of intrinsic parallel placement lanes."""

        return self.topology.width

    @property
    def height(self) -> int:
        """Return the intrinsic series depth."""

        return self.topology.height


@dataclass(frozen=True, slots=True)
class DiffusionSlot:
    """A normalized integer slot for one transistor in a network layout."""

    device: str
    start_net: str
    end_net: str
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class ComplementaryDiffusionPair:
    """Matched pull-up and pull-down networks sharing one output net."""

    output_net: str
    pull_up: DiffusionNetwork
    pull_down: DiffusionNetwork

    @property
    def width(self) -> int:
        """Return the shared placement width in normalized lanes."""

        return max(self.pull_up.width, self.pull_down.width)


def decompose_cmos_block(
    problem: SchematicProblem,
    members: tuple[str, ...],
) -> ComplementaryDiffusionPair | None:
    """Decompose one complementary CMOS block into pull-up and pull-down SP trees.

    ``None`` is returned conservatively when the devices do not form exactly
    one two-terminal complementary network or when either polarity is not
    series-parallel.  Callers can then use their generic placement fallback.
    """

    member_set = set(members)
    primitives = tuple(
        primitive for primitive in problem.primitives if primitive.name in member_set
    )
    if {primitive.name for primitive in primitives} != member_set:
        return None
    pull_up_devices = tuple(
        primitive for primitive in primitives if primitive.kind == DeviceKind.PMOS
    )
    pull_down_devices = tuple(
        primitive for primitive in primitives if primitive.kind == DeviceKind.NMOS
    )
    if len(pull_up_devices) + len(pull_down_devices) != len(primitives):
        return None
    if not pull_up_devices or not pull_down_devices:
        return None

    pull_up_graph = _diffusion_graph(pull_up_devices)
    pull_down_graph = _diffusion_graph(pull_down_devices)
    power_nets = tuple(
        sorted(net for net in pull_up_graph if problem.net(net).role == NetRole.POWER)
    )
    ground_nets = tuple(
        sorted(
            net for net in pull_down_graph if problem.net(net).role == NetRole.GROUND
        )
    )
    if len(power_nets) != 1 or len(ground_nets) != 1:
        return None

    shared_signal_nets = tuple(
        sorted(
            net
            for net in set(pull_up_graph) & set(pull_down_graph)
            if problem.net(net).role == NetRole.SIGNAL
        )
    )
    if not shared_signal_nets:
        return None
    output_net = max(
        shared_signal_nets,
        key=lambda net: (_output_boundary_score(problem, member_set, net), net),
    )
    if (
        _output_boundary_score(problem, member_set, output_net) == 0
        and len(shared_signal_nets) > 1
    ):
        return None

    pull_up_topology = _decompose_network(
        pull_up_graph,
        power_nets[0],
        output_net,
    )
    pull_down_topology = _decompose_network(
        pull_down_graph,
        output_net,
        ground_nets[0],
    )
    if pull_up_topology is None or pull_down_topology is None:
        return None
    if set(iter_diffusion_devices(pull_up_topology)) != {
        primitive.name for primitive in pull_up_devices
    }:
        return None
    if set(iter_diffusion_devices(pull_down_topology)) != {
        primitive.name for primitive in pull_down_devices
    }:
        return None
    return ComplementaryDiffusionPair(
        output_net=output_net,
        pull_up=DiffusionNetwork(
            kind=DeviceKind.PMOS,
            source_net=power_nets[0],
            target_net=output_net,
            topology=pull_up_topology,
        ),
        pull_down=DiffusionNetwork(
            kind=DeviceKind.NMOS,
            source_net=output_net,
            target_net=ground_nets[0],
            topology=pull_down_topology,
        ),
    )


def layout_diffusion_topology(
    topology: DiffusionTopology,
) -> tuple[DiffusionSlot, ...]:
    """Lay out an SP tree with series vertical and parallel horizontal."""

    slots: list[DiffusionSlot] = []
    _layout_topology(topology, x=0, y=0, slots=slots)
    return tuple(sorted(slots, key=lambda slot: slot.device))


def iter_diffusion_devices(topology: DiffusionTopology) -> tuple[str, ...]:
    """Return every source device in deterministic tree order."""

    if isinstance(topology, DiffusionLeaf):
        return (topology.device,)
    return tuple(
        device
        for child in topology.children
        for device in iter_diffusion_devices(child)
    )


def _diffusion_graph(primitives: tuple[Primitive, ...]) -> nx.MultiGraph[str]:
    """Return a device-keyed multigraph over source/drain nets."""

    graph: nx.MultiGraph[str] = nx.MultiGraph()
    for primitive in primitives:
        graph.add_edge(
            primitive.net_for("d"),
            primitive.net_for("s"),
            key=primitive.name,
        )
    return graph


def _output_boundary_score(
    problem: SchematicProblem,
    members: set[str],
    net: str,
) -> int:
    """Rank shared diffusion nets by externally visible output evidence."""

    drawing_net = problem.net(net)
    external_gate_uses = sum(
        primitive.name not in members
        and primitive.kind in {DeviceKind.PMOS, DeviceKind.NMOS}
        and primitive.net_for("g") == net
        for primitive in problem.primitives
    )
    return 4 * int(drawing_net.is_port) + 2 * external_gate_uses


def _decompose_network(
    graph: nx.MultiGraph[str],
    start_net: str,
    end_net: str,
) -> DiffusionTopology | None:
    """Recursively reduce a two-terminal multigraph into an SP tree."""

    if start_net not in graph or end_net not in graph:
        return None
    if not nx.has_path(graph, start_net, end_net):
        return None
    edges = _edge_records(graph)
    if len(edges) == 1:
        left, right, device = edges[0]
        if {left, right} != {start_net, end_net}:
            return None
        return DiffusionLeaf(
            device=device,
            start_net=start_net,
            end_net=end_net,
        )

    parallel_branches = _parallel_branch_graphs(graph, start_net, end_net)
    if len(parallel_branches) > 1:
        children = tuple(
            _decompose_network(branch, start_net, end_net)
            for branch in parallel_branches
        )
        if all(child is not None for child in children):
            return _parallel(tuple(child for child in children if child is not None))

    simple_graph = nx.Graph(graph)
    for cut_net in sorted(nx.articulation_points(simple_graph)):
        if cut_net in {start_net, end_net}:
            continue
        split_graph = simple_graph.copy()
        split_graph.remove_node(cut_net)
        components = tuple(nx.connected_components(split_graph))
        if len(components) != 2:
            continue
        start_component = next(
            (component for component in components if start_net in component),
            None,
        )
        end_component = next(
            (component for component in components if end_net in component),
            None,
        )
        if (
            start_component is None
            or end_component is None
            or start_component == end_component
        ):
            continue
        first = _edge_induced_graph(graph, set(start_component) | {cut_net})
        second = _edge_induced_graph(graph, set(end_component) | {cut_net})
        if _edge_keys(first) | _edge_keys(second) != _edge_keys(graph):
            continue
        first_topology = _decompose_network(first, start_net, cut_net)
        second_topology = _decompose_network(second, cut_net, end_net)
        if first_topology is not None and second_topology is not None:
            return _series((first_topology, second_topology))
    return None


def _parallel_branch_graphs(
    graph: nx.MultiGraph[str],
    start_net: str,
    end_net: str,
) -> tuple[nx.MultiGraph[str], ...]:
    """Return complete two-terminal branches when the graph is parallel."""

    branches: list[nx.MultiGraph[str]] = []
    middle_nodes = set(graph) - {start_net, end_net}
    middle_components = (
        tuple(nx.connected_components(graph.subgraph(middle_nodes)))
        if middle_nodes
        else ()
    )
    for component in middle_components:
        nodes = set(component) | {start_net, end_net}
        branch = _edge_induced_graph(graph, nodes, internal=set(component))
        if (
            branch.number_of_edges() > 0
            and start_net in branch
            and end_net in branch
            and nx.has_path(branch, start_net, end_net)
        ):
            branches.append(branch)
    for left, right, device in _edge_records(graph):
        if {left, right} != {start_net, end_net}:
            continue
        direct_branch: nx.MultiGraph[str] = nx.MultiGraph()
        direct_branch.add_edge(start_net, end_net, key=device)
        branches.append(direct_branch)
    if len(branches) < 2:
        return ()
    if set().union(*(_edge_keys(branch) for branch in branches)) != _edge_keys(graph):
        return ()
    return tuple(sorted(branches, key=lambda branch: min(_edge_keys(branch))))


def _edge_induced_graph(
    graph: nx.MultiGraph[str],
    nodes: set[str],
    *,
    internal: set[str] | None = None,
) -> nx.MultiGraph[str]:
    """Copy edges contained in ``nodes``, optionally touching an internal set."""

    result: nx.MultiGraph[str] = nx.MultiGraph()
    for left, right, device in _edge_records(graph):
        if left not in nodes or right not in nodes:
            continue
        if internal is not None and left not in internal and right not in internal:
            continue
        result.add_edge(left, right, key=device)
    return result


def _edge_records(graph: nx.MultiGraph[str]) -> tuple[tuple[str, str, str], ...]:
    """Return stable ``(left, right, device)`` graph edge records."""

    return tuple(
        sorted(
            (
                min(str(left), str(right)),
                max(str(left), str(right)),
                str(device),
            )
            for left, right, device in graph.edges(keys=True)
        )
    )


def _edge_keys(graph: nx.MultiGraph[str]) -> set[str]:
    """Return source-device keys from a diffusion multigraph."""

    return {device for _left, _right, device in _edge_records(graph)}


def _series(children: tuple[DiffusionTopology, ...]) -> DiffusionTopology:
    """Build a flattened series node."""

    flattened = tuple(
        grandchild
        for child in children
        for grandchild in (
            child.children if isinstance(child, DiffusionSeries) else (child,)
        )
    )
    return flattened[0] if len(flattened) == 1 else DiffusionSeries(flattened)


def _parallel(children: tuple[DiffusionTopology, ...]) -> DiffusionTopology:
    """Build a flattened parallel node."""

    flattened = tuple(
        grandchild
        for child in children
        for grandchild in (
            child.children if isinstance(child, DiffusionParallel) else (child,)
        )
    )
    return flattened[0] if len(flattened) == 1 else DiffusionParallel(flattened)


def _layout_topology(
    topology: DiffusionTopology,
    *,
    x: int,
    y: int,
    slots: list[DiffusionSlot],
) -> None:
    """Append normalized leaf slots for one recursively measured topology."""

    if isinstance(topology, DiffusionLeaf):
        slots.append(
            DiffusionSlot(
                device=topology.device,
                start_net=topology.start_net,
                end_net=topology.end_net,
                x=x,
                y=y,
            )
        )
        return
    if isinstance(topology, DiffusionSeries):
        y_cursor = y
        for child in topology.children:
            _layout_topology(
                child,
                x=x + (topology.width - child.width) // 2,
                y=y_cursor,
                slots=slots,
            )
            y_cursor += child.height
        return
    x_cursor = x
    for child in topology.children:
        _layout_topology(
            child,
            x=x_cursor,
            y=y + (topology.height - child.height) // 2,
            slots=slots,
        )
        x_cursor += child.width

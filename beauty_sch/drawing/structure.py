"""Topology-aware structural analysis for transistor schematics.

The electrical netlist remains the source of truth.  This module derives a
small, immutable block graph that placement and routing algorithms may use as
an optimization hint.  A block is never allowed to replace a CDL primitive;
its ``members`` field always points back to the original device instances.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import Partition, Primitive, SchematicState


@dataclass(frozen=True, slots=True)
class StructuralBlock:
    """A topology-derived macro containing one or more CDL primitives."""

    name: str
    kind: str
    members: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    feedback: bool = False
    confidence: float = 0.0

    @property
    def device_count(self) -> int:
        """Return the number of source primitives represented by the block."""

        return len(self.members)


@dataclass(frozen=True, slots=True)
class StructuralEdge:
    """A directed block dependency carried by one signal net."""

    source: str
    target: str
    net: str


@dataclass(frozen=True, slots=True)
class StructuralAnalysis:
    """Immutable structural view consumed by partition and placement plugins."""

    blocks: tuple[StructuralBlock, ...]
    edges: tuple[StructuralEdge, ...]
    coverage: float

    @property
    def device_to_block(self) -> dict[str, str]:
        """Return a source-device to block-name lookup."""

        return {device: block.name for block in self.blocks for device in block.members}

    @property
    def block_depths(self) -> dict[str, int]:
        """Return left-to-right logic depths, collapsing feedback SCCs."""

        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_nodes_from(block.name for block in self.blocks)
        graph.add_edges_from((edge.source, edge.target) for edge in self.edges)
        if not graph:
            return {}
        components = tuple(nx.strongly_connected_components(graph))
        component_of = {
            block: index
            for index, component in enumerate(components)
            for block in component
        }
        condensation: nx.DiGraph[int] = nx.DiGraph()
        condensation.add_nodes_from(range(len(components)))
        condensation.add_edges_from(
            (component_of[source], component_of[target])
            for source, target in graph.edges
            if component_of[source] != component_of[target]
        )
        depths: dict[int, int] = {}
        for component in nx.topological_sort(condensation):
            predecessors = condensation.predecessors(component)
            depths[component] = max(
                (depths[parent] + 1 for parent in predecessors),
                default=0,
            )
        return {block: depths[component_of[block]] for block in graph.nodes}

    @property
    def partitions(self) -> tuple[Partition, ...]:
        """Return deterministic partition objects in data-flow order."""

        depths = self.block_depths
        ordered = sorted(
            self.blocks,
            key=lambda block: (depths.get(block.name, 0), block.kind, block.name),
        )
        return tuple(
            Partition(name=block.name, members=block.members) for block in ordered
        )

    def summary(self) -> str:
        """Return a compact annotation suitable for stage snapshots."""

        kinds: dict[str, int] = {}
        for block in self.blocks:
            kinds[block.kind] = kinds.get(block.kind, 0) + 1
        kind_text = ",".join(f"{kind}:{kinds[kind]}" for kind in sorted(kinds))
        return (
            f"blocks={len(self.blocks)};coverage={self.coverage:.3f};kinds={kind_text}"
        )


def analyze_structure(state: SchematicState) -> StructuralAnalysis:
    """Derive complementary, transmission-gate, and residual logic blocks.

    The recognizers are intentionally conservative.  A pair is promoted to a
    named motif only when its electrical endpoints prove the motif; all other
    devices are retained in connected residual blocks.  This makes the result
    useful for unfamiliar foundry cells without pretending to infer a Boolean
    function from incomplete evidence.
    """

    primitives = tuple(
        primitive
        for primitive in state.problem.primitives
        if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}
    )
    if not primitives:
        return StructuralAnalysis(blocks=(), edges=(), coverage=0.0)

    pmos = tuple(item for item in primitives if item.kind == DeviceKind.PMOS)
    nmos = tuple(item for item in primitives if item.kind == DeviceKind.NMOS)
    used: set[str] = set()
    raw_blocks: list[
        tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], float]
    ] = []

    power_nets = {net.name for net in state.problem.nets if net.role == NetRole.POWER}
    ground_nets = {net.name for net in state.problem.nets if net.role == NetRole.GROUND}

    for p_device in sorted(pmos, key=lambda item: item.name):
        p_endpoints = {p_device.net_for("d"), p_device.net_for("s")}
        p_output = p_endpoints - power_nets
        if len(p_output) != 1 or not p_endpoints & power_nets:
            continue
        n_candidates = [
            candidate
            for candidate in nmos
            if (
                candidate.name not in used
                and candidate.net_for("g") == p_device.net_for("g")
                and candidate.net_for("d") != candidate.net_for("s")
                and (
                    candidate.net_for("d") in ground_nets
                    or candidate.net_for("s") in ground_nets
                )
            )
        ]
        for n_device in n_candidates:
            n_endpoints = {n_device.net_for("d"), n_device.net_for("s")}
            n_output = n_endpoints - ground_nets
            if len(n_output) != 1 or not n_endpoints & ground_nets:
                continue
            if n_output != p_output:
                continue
            if p_device.name in used or n_device.name in used:
                continue
            output = next(iter(p_output))
            raw_blocks.append(
                (
                    "inverter",
                    tuple(sorted((p_device.name, n_device.name))),
                    (p_device.net_for("g"),),
                    (output,),
                    1.0,
                )
            )
            used.update((p_device.name, n_device.name))
            break

    # Complementary pass gates are kept atomic even when their control
    # inverter is not recognized in the same cell.
    for p_device in sorted(pmos, key=lambda item: item.name):
        if p_device.name in used:
            continue
        endpoints = {p_device.net_for("d"), p_device.net_for("s")}
        if len(endpoints) != 2 or endpoints & power_nets or endpoints & ground_nets:
            continue
        for n_device in sorted(nmos, key=lambda item: item.name):
            if n_device.name in used:
                continue
            if {n_device.net_for("d"), n_device.net_for("s")} != endpoints:
                continue
            if p_device.net_for("g") == n_device.net_for("g"):
                continue
            raw_blocks.append(
                (
                    "transmission_gate",
                    tuple(sorted((p_device.name, n_device.name))),
                    tuple(sorted((p_device.net_for("g"), n_device.net_for("g")))),
                    tuple(sorted(endpoints)),
                    0.9,
                )
            )
            used.update((p_device.name, n_device.name))
            break

    residual = tuple(item for item in primitives if item.name not in used)
    residual_blocks = _residual_blocks(state, residual)
    raw_blocks.extend(residual_blocks)

    blocks = _materialize_blocks(state, raw_blocks)
    edges = _block_edges(state, blocks)
    motif_devices = sum(
        len(members)
        for kind, members, _inputs, _outputs, _confidence in raw_blocks
        if kind in {"inverter", "transmission_gate"}
    )
    coverage = motif_devices / max(1, len(primitives))
    return StructuralAnalysis(blocks=blocks, edges=edges, coverage=coverage)


def _residual_blocks(
    state: SchematicState,
    residual: tuple[Primitive, ...],
) -> list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], float]]:
    """Group unrecognized devices by non-rail diffusion connectivity."""

    if not residual:
        return []
    graph: nx.Graph[str] = nx.Graph()
    graph.add_nodes_from(item.name for item in residual)
    by_net: dict[str, list[str]] = {}
    for primitive in residual:
        for pin in primitive.pins:
            # Gate nets express dependencies between logic stages; they do not
            # make the stages one physical diffusion macro.  Including them
            # here collapses an entire connected cell into one residual block
            # and destroys the hierarchy needed by placement.
            if pin.terminal not in {"d", "s"}:
                continue
            if state.problem.net(pin.net).role in {NetRole.POWER, NetRole.GROUND}:
                continue
            by_net.setdefault(pin.net, []).append(primitive.name)
    for devices in by_net.values():
        for left, right in nx.utils.pairwise(devices):
            graph.add_edge(left, right)
        if len(devices) > 2:
            for left in devices:
                for right in devices:
                    if left < right:
                        graph.add_edge(left, right)

    components = sorted(
        (tuple(sorted(component)) for component in nx.connected_components(graph)),
        key=lambda members: members[0],
    )
    result: list[
        tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], float]
    ] = []
    for members in components:
        inputs, outputs = _block_io(state, members)
        result.append(("logic", members, inputs, outputs, 0.35))
    return result


def _materialize_blocks(
    state: SchematicState,
    raw_blocks: list[
        tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], float]
    ],
) -> tuple[StructuralBlock, ...]:
    """Assign stable names and feedback flags to raw blocks."""

    provisional = [
        StructuralBlock(
            name=f"raw_{index}",
            kind=kind,
            members=tuple(sorted(members)),
            inputs=tuple(sorted(inputs)),
            outputs=tuple(sorted(outputs)),
            confidence=confidence,
        )
        for index, (kind, members, inputs, outputs, confidence) in enumerate(raw_blocks)
    ]
    edges = _block_edges(state, provisional)
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(block.name for block in provisional)
    graph.add_edges_from((edge.source, edge.target) for edge in edges)
    feedback_nodes = {
        node
        for component in nx.strongly_connected_components(graph)
        if len(component) > 1
        for node in component
    }
    named = tuple(
        StructuralBlock(
            name=f"B{index:02d}_{block.kind}",
            kind=block.kind,
            members=block.members,
            inputs=block.inputs,
            outputs=block.outputs,
            feedback=block.name in feedback_nodes,
            confidence=block.confidence,
        )
        for index, block in enumerate(
            sorted(provisional, key=lambda item: (item.kind, item.members))
        )
    )
    return named


def _block_edges(
    state: SchematicState,
    blocks: tuple[StructuralBlock, ...] | list[StructuralBlock],
) -> tuple[StructuralEdge, ...]:
    """Connect a diffusion producer to gate/diffusion consumers."""

    owner = {device: block.name for block in blocks for device in block.members}
    per_net: dict[str, dict[str, set[str]]] = {}
    for primitive in state.problem.primitives:
        block_name = owner.get(primitive.name)
        if block_name is None:
            continue
        for pin in primitive.pins:
            if pin.terminal in {"d", "s"}:
                per_net.setdefault(pin.net, {}).setdefault("diffusion", set()).add(
                    block_name
                )
            elif pin.terminal == "g":
                per_net.setdefault(pin.net, {}).setdefault("gate", set()).add(
                    block_name
                )
    edges: set[StructuralEdge] = set()
    for net, uses in per_net.items():
        sources = uses.get("diffusion", set())
        sinks = uses.get("gate", set())
        for source in sources:
            for sink in sinks:
                if source != sink:
                    edges.add(StructuralEdge(source=source, target=sink, net=net))
    return tuple(sorted(edges, key=lambda edge: (edge.source, edge.target, edge.net)))


def _block_io(
    state: SchematicState, members: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return non-rail gate inputs and diffusion outputs for one block."""

    member_set = set(members)
    inputs: set[str] = set()
    outputs: set[str] = set()
    for primitive in state.problem.primitives:
        if primitive.name not in member_set:
            continue
        for pin in primitive.pins:
            try:
                role = state.problem.net(pin.net).role
            except KeyError:
                role = NetRole.SIGNAL
            if role in {NetRole.POWER, NetRole.GROUND}:
                continue
            if pin.terminal == "g":
                inputs.add(pin.net)
            elif pin.terminal in {"d", "s"}:
                outputs.add(pin.net)
    return tuple(sorted(inputs)), tuple(sorted(outputs))

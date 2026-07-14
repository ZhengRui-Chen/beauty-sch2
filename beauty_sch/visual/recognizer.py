"""Topology-only semantic recognition for transistor-level schematics.

The recognizer deliberately avoids cell names, primitive names, and foundry
model names.  It starts from the conservative atomic blocks produced by
``analyze_structure`` and derives overlapping semantic claims from electrical
connectivity: local state loops, transmission-gate mux trees, fused state/input
logic, control families, and high-importance signal flows.

Every non-atomic claim carries references to the exact source blocks and nets
that justified it.  The result is therefore useful both as input to a visual
grammar planner and as a debuggable recognition artifact.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import SchematicProblem, SchematicState
from beauty_sch.drawing.structure import (
    StructuralAnalysis,
    StructuralBlock,
    StructuralEdge,
    analyze_structure,
)
from beauty_sch.visual.contracts import VisualContext
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    ControlRelation,
    FeedbackRelation,
    FlowPath,
    InterfaceDirection,
    MotifInterface,
    MotifRef,
    NetRef,
    NetSemantics,
    PortRef,
    PrimitiveRef,
    RepetitionRelation,
    RoleBinding,
    SemanticEvidence,
    SemanticMotif,
    SemanticRelation,
    SemanticSubjectRef,
    SignalRole,
    SymmetryRelation,
)

_RECOGNIZER_NAME = "structural-semantic"


@dataclass(frozen=True, slots=True)
class _Topology:
    """Indexed structural and terminal connectivity for one problem."""

    problem: SchematicProblem
    analysis: StructuralAnalysis
    blocks: dict[str, StructuralBlock]
    block_by_device: dict[str, str]
    edges_by_pair: dict[tuple[str, str], tuple[StructuralEdge, ...]]
    gate_blocks: dict[str, frozenset[str]]
    diffusion_blocks: dict[str, frozenset[str]]
    gate_devices: dict[str, tuple[str, ...]]
    signal_ports: tuple[str, ...]
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PortFamilies:
    """Port-to-conditioned-net provenance through inverter chains."""

    nets_by_port: dict[str, frozenset[str]]
    inverters_by_port: dict[str, tuple[str, ...]]
    ports_by_net: dict[str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class _LocalLoop:
    """One reciprocal logic/inverter state loop."""

    motif_id: str
    forward_block: str
    feedback_block: str
    forward_net: str
    feedback_net: str

    @property
    def blocks(self) -> frozenset[str]:
        """Return the structural blocks participating in the loop."""

        return frozenset((self.forward_block, self.feedback_block))


@dataclass(frozen=True, slots=True)
class _OuterFeedback:
    """One residual inter-loop cycle after local hold edges are removed."""

    source: str
    target: str
    net: str
    source_loop: str
    target_loop: str


@dataclass(frozen=True, slots=True)
class _MuxTree:
    """A rooted transmission-gate tree terminated by an output inverter."""

    motif_id: str
    root_net: str
    output_block: str
    output_port: str
    graph: nx.Graph[str]
    tg_by_edge: dict[frozenset[str], str]
    leaf_blocks: dict[str, str]
    leaf_ports: dict[str, str]
    control_ports: tuple[str, ...]
    control_by_tg: dict[str, str]
    control_blocks: tuple[str, ...]
    tg_blocks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ClockGate:
    """A clock backbone gated by a separately latched control."""

    motif_id: str
    clock_port: str
    loop: _LocalLoop
    merge_block: str
    clock_path: tuple[str, ...]
    output_path: tuple[str, ...]
    output_port: str
    control_ports: tuple[str, ...]


class StructuralSemanticRecognizer:
    """Recognize semantic circuit narratives using topology alone.

    The recognizer returns one deterministic interpretation.  It is designed
    as a portfolio-compatible plugin: future recognizers may return competing
    interpretations without changing this implementation or the visual IR.
    """

    @property
    def name(self) -> str:
        """Return the stable plugin name."""

        return _RECOGNIZER_NAME

    def recognize(
        self,
        problem: SchematicProblem,
        context: VisualContext,
    ) -> tuple[CircuitVisualIR, ...]:
        """Return a topology-supported semantic interpretation of ``problem``."""

        del context  # Recognition is deterministic and policy-independent.
        if not problem.primitives:
            return ()
        topology = _build_topology(problem)
        atomic = _atomic_motifs(topology)
        atomic_by_block = {
            block_name: f"atom:{block_name}" for block_name in topology.blocks
        }

        loops = _local_loops(topology)
        loop_motifs = tuple(
            _loop_motif(topology, loop, atomic_by_block) for loop in loops
        )
        families = _port_families(topology)
        outer_feedback = _outer_feedback(topology, families, loops)
        mux_trees = _mux_trees(topology, families)
        clock_ports = _clock_ports(topology, families, loops)
        clock_gates = _clock_gates(
            topology,
            families,
            loops,
            outer_feedback,
            clock_ports,
        )

        roles, confidence = _infer_net_roles(
            topology,
            families,
            loops,
            outer_feedback,
            mux_trees,
            clock_ports,
            clock_gates,
        )
        fused_motifs = _fused_logic_motifs(
            topology,
            families,
            loops,
            roles,
            atomic_by_block,
        )
        mux_motifs = tuple(
            _mux_motif(topology, tree, atomic_by_block) for tree in mux_trees
        )
        clock_gate_motifs = tuple(
            _clock_gate_motif(topology, gate, families, atomic_by_block)
            for gate in clock_gates
        )
        chain_motifs = _state_chain_motifs(
            topology,
            loops,
            outer_feedback,
            fused_motifs,
        )

        motifs = (
            *atomic,
            *loop_motifs,
            *fused_motifs,
            *mux_motifs,
            *clock_gate_motifs,
            *chain_motifs,
        )
        motif_ids = {motif.motif_id for motif in motifs}
        relations: list[SemanticRelation] = []
        relations.extend(_feedback_relations(loops, outer_feedback, motif_ids))
        relations.extend(_mux_relations(mux_trees, atomic_by_block))
        relations.extend(
            _generic_flows(
                topology,
                families,
                loops,
                outer_feedback,
                mux_trees,
                clock_gates,
                roles,
                atomic_by_block,
            )
        )
        relations.extend(_control_relations(topology, roles, atomic_by_block))
        relations.extend(_state_relations(topology, loops, atomic_by_block))

        _apply_flow_roles(relations, roles, confidence)
        net_semantics = _net_semantics(problem, roles, confidence)
        roots = _root_motifs(motifs)
        interpretation = CircuitVisualIR(
            source=problem,
            interpretation_id="structural-semantic-v1",
            motifs=motifs,
            relations=tuple(relations),
            net_semantics=net_semantics,
            roots=roots,
        )
        return (interpretation,)


def _build_topology(problem: SchematicProblem) -> _Topology:
    """Build stable structural, terminal, and boundary indexes."""

    analysis = analyze_structure(SchematicState(problem=problem))
    blocks = {block.name: block for block in analysis.blocks}
    block_by_device = analysis.device_to_block
    edges_by_pair_mutable: dict[tuple[str, str], list[StructuralEdge]] = defaultdict(
        list
    )
    for edge in analysis.edges:
        edges_by_pair_mutable[(edge.source, edge.target)].append(edge)

    gate_blocks_mutable: dict[str, set[str]] = defaultdict(set)
    diffusion_blocks_mutable: dict[str, set[str]] = defaultdict(set)
    gate_devices_mutable: dict[str, list[str]] = defaultdict(list)
    for primitive in problem.primitives:
        block_name = block_by_device.get(primitive.name)
        for pin in primitive.pins:
            if pin.terminal == "g":
                gate_devices_mutable[pin.net].append(primitive.name)
                if block_name is not None:
                    gate_blocks_mutable[pin.net].add(block_name)
            elif pin.terminal in {"d", "s"} and block_name is not None:
                diffusion_blocks_mutable[pin.net].add(block_name)

    signal_ports = tuple(
        net
        for net in problem.ports
        if problem.net(net).role not in {NetRole.POWER, NetRole.GROUND}
    )
    output_ports = tuple(
        net
        for net in signal_ports
        if any(
            net in block.outputs and block.kind != "transmission_gate"
            for block in blocks.values()
        )
    )
    input_ports = tuple(net for net in signal_ports if net not in output_ports)
    return _Topology(
        problem=problem,
        analysis=analysis,
        blocks=blocks,
        block_by_device=block_by_device,
        edges_by_pair={
            pair: tuple(sorted(edges, key=lambda edge: edge.net))
            for pair, edges in edges_by_pair_mutable.items()
        },
        gate_blocks={
            net: frozenset(names) for net, names in gate_blocks_mutable.items()
        },
        diffusion_blocks={
            net: frozenset(names) for net, names in diffusion_blocks_mutable.items()
        },
        gate_devices={
            net: tuple(sorted(names)) for net, names in gate_devices_mutable.items()
        },
        signal_ports=signal_ports,
        input_ports=input_ports,
        output_ports=output_ports,
    )


def _atomic_motifs(topology: _Topology) -> tuple[SemanticMotif, ...]:
    """Materialize every conservative structural block as an atomic motif."""

    motifs: list[SemanticMotif] = []
    covered: set[str] = set()
    for block in sorted(topology.blocks.values(), key=lambda item: item.name):
        covered.update(block.members)
        if block.kind == "inverter":
            kind = "logic.inverter"
        elif block.kind == "transmission_gate":
            kind = "switch.transmission_gate"
        else:
            kind = "logic.static_cmos"
        interfaces: list[MotifInterface] = []
        input_direction = InterfaceDirection.INPUT
        output_direction = InterfaceDirection.OUTPUT
        if block.kind == "transmission_gate":
            output_direction = InterfaceDirection.BIDIRECTIONAL
        interfaces.extend(
            MotifInterface(f"input:{index}", NetRef(net), input_direction)
            for index, net in enumerate(block.inputs)
        )
        interfaces.extend(
            MotifInterface(f"output:{index}", NetRef(net), output_direction)
            for index, net in enumerate(block.outputs)
        )
        subjects: tuple[SemanticSubjectRef, ...] = (
            *(PrimitiveRef(name) for name in block.members),
            *(NetRef(net) for net in (*block.inputs, *block.outputs)),
        )
        motifs.append(
            SemanticMotif(
                motif_id=f"atom:{block.name}",
                kind=kind,
                devices=tuple(PrimitiveRef(name) for name in block.members),
                interfaces=tuple(interfaces),
                bindings=(
                    RoleBinding(
                        "source_devices",
                        tuple(PrimitiveRef(name) for name in block.members),
                    ),
                ),
                confidence=block.confidence,
                evidence=(
                    SemanticEvidence(
                        _RECOGNIZER_NAME,
                        f"atomic.{block.kind}",
                        subjects,
                        detail=(
                            f"gate inputs={','.join(block.inputs)}; "
                            f"diffusion interfaces={','.join(block.outputs)}"
                        ),
                    ),
                ),
            )
        )

    # ``analyze_structure`` currently covers MOS devices.  Preserve complete
    # source traceability for any other primitive kind without claiming logic.
    for primitive in sorted(topology.problem.primitives, key=lambda item: item.name):
        if primitive.name in covered:
            continue
        motifs.append(
            SemanticMotif(
                motif_id=f"atom:primitive:{primitive.name}",
                kind="device.atomic",
                devices=(PrimitiveRef(primitive.name),),
                confidence=1.0,
                evidence=(
                    SemanticEvidence(
                        _RECOGNIZER_NAME,
                        "atomic.unclassified_primitive",
                        (PrimitiveRef(primitive.name),),
                    ),
                ),
            )
        )
    return tuple(motifs)


def _local_loops(topology: _Topology) -> tuple[_LocalLoop, ...]:
    """Recognize reciprocal two-block state loops without consuming atoms."""

    loops: list[_LocalLoop] = []
    names = sorted(topology.blocks)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            left_to_right = topology.edges_by_pair.get((left, right), ())
            right_to_left = topology.edges_by_pair.get((right, left), ())
            if not left_to_right or not right_to_left:
                continue
            left_block = topology.blocks[left]
            right_block = topology.blocks[right]
            if "transmission_gate" in {left_block.kind, right_block.kind}:
                continue
            if left_block.kind != "inverter" and right_block.kind == "inverter":
                forward, feedback = left, right
                forward_edges, feedback_edges = left_to_right, right_to_left
            elif right_block.kind != "inverter" and left_block.kind == "inverter":
                forward, feedback = right, left
                forward_edges, feedback_edges = right_to_left, left_to_right
            else:
                forward, feedback = left, right
                forward_edges, feedback_edges = left_to_right, right_to_left
            forward_edge = min(forward_edges, key=lambda edge: edge.net)
            feedback_edge = min(feedback_edges, key=lambda edge: edge.net)
            loops.append(
                _LocalLoop(
                    motif_id=f"state-loop:{forward}:{feedback}",
                    forward_block=forward,
                    feedback_block=feedback,
                    forward_net=forward_edge.net,
                    feedback_net=feedback_edge.net,
                )
            )
    return tuple(loops)


def _loop_motif(
    topology: _Topology,
    loop: _LocalLoop,
    atomic_by_block: dict[str, str],
) -> SemanticMotif:
    """Build one overlapping local-state motif."""

    devices = tuple(
        PrimitiveRef(name)
        for name in sorted(
            {
                *topology.blocks[loop.forward_block].members,
                *topology.blocks[loop.feedback_block].members,
            }
        )
    )
    forward_ref = MotifRef(atomic_by_block[loop.forward_block])
    feedback_ref = MotifRef(atomic_by_block[loop.feedback_block])
    return SemanticMotif(
        motif_id=loop.motif_id,
        kind="memory.local_state_loop",
        devices=devices,
        children=(forward_ref, feedback_ref),
        interfaces=(
            MotifInterface(
                "state_complement",
                NetRef(loop.forward_net),
                InterfaceDirection.BIDIRECTIONAL,
            ),
            MotifInterface(
                "state_true",
                NetRef(loop.feedback_net),
                InterfaceDirection.BIDIRECTIONAL,
            ),
        ),
        bindings=(
            RoleBinding("forward_stage", (forward_ref,)),
            RoleBinding("feedback_stage", (feedback_ref,)),
            RoleBinding(
                "state_pair",
                (NetRef(loop.forward_net), NetRef(loop.feedback_net)),
            ),
        ),
        confidence=0.96,
        evidence=(
            SemanticEvidence(
                _RECOGNIZER_NAME,
                "state.reciprocal_block_edges",
                (
                    forward_ref,
                    NetRef(loop.forward_net),
                    feedback_ref,
                    NetRef(loop.feedback_net),
                ),
                detail=(
                    f"{loop.forward_block} --{loop.forward_net}--> "
                    f"{loop.feedback_block} --{loop.feedback_net}--> "
                    f"{loop.forward_block}"
                ),
            ),
        ),
    )


def _outer_feedback(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
) -> tuple[_OuterFeedback, ...]:
    """Find inter-loop returns after ordering stages from entry to output.

    A pair of coupled state loops normally has both a forward transfer edge and
    a functional return edge.  Pure SCC membership cannot distinguish them.
    Boundary incidence can: the first stage receives more external inputs,
    while the last stage directly drives more output buffers.  This ordering is
    topology-only and leaves equal-score cases to the conservative cycle test.
    """

    loop_by_block = {block: loop for loop in loops for block in loop.blocks}
    local_feedback = {
        (loop.feedback_block, loop.forward_block, loop.feedback_net) for loop in loops
    }
    candidate_edges = tuple(
        edge
        for edge in topology.analysis.edges
        if (edge.source, edge.target, edge.net) not in local_feedback
        and edge.source in loop_by_block
        and edge.target in loop_by_block
        and loop_by_block[edge.source] != loop_by_block[edge.target]
    )
    entry_score = {
        loop.motif_id: sum(
            any(
                topology.gate_blocks.get(net, frozenset()) & loop.blocks
                for net in family
            )
            for family in families.nets_by_port.values()
        )
        for loop in loops
    }
    output_blocks = {
        block.name
        for block in topology.blocks.values()
        if set(block.outputs) & set(topology.output_ports)
    }
    exit_score = {
        loop.motif_id: sum(
            edge.source in loop.blocks and edge.target in output_blocks
            for edge in topology.analysis.edges
        )
        for loop in loops
    }
    ordered_loops = tuple(
        sorted(
            loops,
            key=lambda loop: (
                -entry_score[loop.motif_id],
                exit_score[loop.motif_id],
                loop.motif_id,
            ),
        )
    )
    position = {loop.motif_id: index for index, loop in enumerate(ordered_loops)}

    result: list[_OuterFeedback] = []
    for candidate in candidate_edges:
        source_loop = loop_by_block[candidate.source]
        target_loop = loop_by_block[candidate.target]
        if position[source_loop.motif_id] < position[target_loop.motif_id]:
            continue
        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_nodes_from(topology.blocks)
        graph.add_edges_from(
            (edge.source, edge.target)
            for edge in topology.analysis.edges
            if (edge.source, edge.target, edge.net) not in local_feedback
            and not (
                edge.source == candidate.source and edge.target == candidate.target
            )
        )
        if not nx.has_path(graph, candidate.target, candidate.source):
            continue
        result.append(
            _OuterFeedback(
                candidate.source,
                candidate.target,
                candidate.net,
                source_loop.motif_id,
                target_loop.motif_id,
            )
        )
    return tuple(sorted(result, key=lambda item: (item.source, item.target, item.net)))


def _port_families(topology: _Topology) -> _PortFamilies:
    """Propagate boundary-port provenance through recognized inverters."""

    inverter_edges = tuple(
        (block.name, block.inputs[0], block.outputs[0])
        for block in topology.blocks.values()
        if block.kind == "inverter"
        and len(block.inputs) == 1
        and len(block.outputs) == 1
    )
    nets_by_port: dict[str, set[str]] = {port: {port} for port in topology.input_ports}
    inverters_by_port: dict[str, set[str]] = {
        port: set() for port in topology.input_ports
    }
    changed = True
    while changed:
        changed = False
        for port in topology.input_ports:
            family = nets_by_port[port]
            for block_name, input_net, output_net in inverter_edges:
                if input_net not in family or output_net in family:
                    continue
                family.add(output_net)
                inverters_by_port[port].add(block_name)
                changed = True
    ports_by_net_mutable: dict[str, set[str]] = defaultdict(set)
    for port, nets in nets_by_port.items():
        for net in nets:
            ports_by_net_mutable[net].add(port)
    return _PortFamilies(
        nets_by_port={port: frozenset(nets) for port, nets in nets_by_port.items()},
        inverters_by_port={
            port: tuple(sorted(blocks)) for port, blocks in inverters_by_port.items()
        },
        ports_by_net={
            net: frozenset(ports) for net, ports in ports_by_net_mutable.items()
        },
    )


def _mux_trees(
    topology: _Topology,
    families: _PortFamilies,
) -> tuple[_MuxTree, ...]:
    """Recognize rooted binary trees made entirely from transmission gates."""

    graph: nx.Graph[str] = nx.Graph()
    tg_by_edge: dict[frozenset[str], str] = {}
    for block in topology.blocks.values():
        if block.kind != "transmission_gate" or len(block.outputs) != 2:
            continue
        left, right = block.outputs
        if graph.has_edge(left, right):
            continue
        graph.add_edge(left, right)
        tg_by_edge[frozenset((left, right))] = block.name

    trees: list[_MuxTree] = []
    for component in sorted(nx.connected_components(graph), key=lambda item: min(item)):
        branch = graph.subgraph(component).copy()
        if branch.number_of_edges() < 2 or not nx.is_tree(branch):
            continue
        root_candidates: list[tuple[str, str, str]] = []
        for root in sorted(component):
            for block in topology.blocks.values():
                if (
                    block.kind == "inverter"
                    and block.inputs == (root,)
                    and len(block.outputs) == 1
                    and block.outputs[0] in topology.output_ports
                ):
                    root_candidates.append((root, block.name, block.outputs[0]))
        for root, output_block, output_port in root_candidates:
            leaves = tuple(
                net
                for net in sorted(component)
                if branch.degree[net] == 1 and net != root
            )
            leaf_blocks: dict[str, str] = {}
            leaf_ports: dict[str, str] = {}
            for leaf in leaves:
                candidates = [
                    block
                    for block in topology.blocks.values()
                    if block.kind == "inverter"
                    and block.outputs == (leaf,)
                    and len(block.inputs) == 1
                    and block.inputs[0] in topology.input_ports
                ]
                if len(candidates) != 1:
                    break
                leaf_blocks[leaf] = candidates[0].name
                leaf_ports[leaf] = candidates[0].inputs[0]
            if len(leaf_blocks) != len(leaves) or len(leaves) < 2:
                continue

            component_tg = tuple(
                sorted(
                    tg_by_edge[frozenset((left, right))] for left, right in branch.edges
                )
            )
            controls: set[str] = set()
            control_by_tg: dict[str, str] = {}
            valid_controls = True
            for tg_name in component_tg:
                control_nets = set(topology.blocks[tg_name].inputs)
                matches = [
                    port
                    for port, family in families.nets_by_port.items()
                    if control_nets <= family and len(control_nets) == 2
                ]
                if len(matches) != 1:
                    valid_controls = False
                    break
                controls.add(matches[0])
                control_by_tg[tg_name] = matches[0]
            if not valid_controls:
                continue

            # Rooting a binary mux tree turns every non-leaf node into a
            # two-child merge.  This excludes arbitrary pass-gate meshes.
            binary = True
            for node in component:
                child_count = sum(
                    nx.shortest_path_length(branch, root, neighbor)
                    > nx.shortest_path_length(branch, root, node)
                    for neighbor in branch.neighbors(node)
                )
                if node not in leaves and child_count != 2:
                    binary = False
                    break
            if not binary:
                continue
            control_blocks = tuple(
                sorted(
                    {
                        block
                        for port in controls
                        for block in families.inverters_by_port[port]
                    }
                )
            )
            trees.append(
                _MuxTree(
                    motif_id=f"mux-tree:{root}",
                    root_net=root,
                    output_block=output_block,
                    output_port=output_port,
                    graph=branch,
                    tg_by_edge={
                        edge: block
                        for edge, block in tg_by_edge.items()
                        if edge <= component
                    },
                    leaf_blocks=leaf_blocks,
                    leaf_ports=leaf_ports,
                    control_ports=tuple(sorted(controls)),
                    control_by_tg=control_by_tg,
                    control_blocks=control_blocks,
                    tg_blocks=component_tg,
                )
            )
            break
    return tuple(trees)


def _clock_ports(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
) -> tuple[str, ...]:
    """Find phase families generated by at least two cascaded inverters."""

    loop_blocks = {block for loop in loops for block in loop.blocks}
    result = []
    for port in topology.input_ports:
        family = families.nets_by_port[port]
        if len(families.inverters_by_port[port]) < 2:
            continue
        if any(
            topology.gate_blocks.get(net, frozenset()) & loop_blocks for net in family
        ):
            result.append(port)
    return tuple(sorted(result))


def _oriented_graph(
    topology: _Topology,
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
) -> nx.DiGraph[str]:
    """Return block flow with semantic feedback edges removed."""

    excluded = {
        (loop.feedback_block, loop.forward_block, loop.feedback_net) for loop in loops
    } | {(item.source, item.target, item.net) for item in outer_feedback}
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(topology.blocks)
    graph.add_edges_from(
        (edge.source, edge.target)
        for edge in topology.analysis.edges
        if (edge.source, edge.target, edge.net) not in excluded
    )
    return graph


def _clock_gates(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
    clock_ports: tuple[str, ...],
) -> tuple[_ClockGate, ...]:
    """Recognize a clock path merged with a separately latched control."""

    graph = _oriented_graph(topology, loops, outer_feedback)
    loop_blocks = {block for loop in loops for block in loop.blocks}
    output_blocks = {
        port: next(
            (block.name for block in topology.blocks.values() if port in block.outputs),
            "",
        )
        for port in topology.output_ports
    }
    result: list[_ClockGate] = []
    for clock_port in clock_ports:
        clock_family = families.nets_by_port[clock_port]
        source_blocks = [
            block.name
            for block in topology.blocks.values()
            if clock_port in block.inputs
        ]
        for loop in loops:
            for merge in sorted(topology.blocks):
                if merge in loop_blocks:
                    continue
                loop_edges = [
                    edge
                    for edge in topology.analysis.edges
                    if edge.source in loop.blocks and edge.target == merge
                ]
                if not loop_edges or not (
                    set(topology.blocks[merge].inputs) & clock_family
                ):
                    continue
                for output_port, output_block in output_blocks.items():
                    if not output_block or not nx.has_path(graph, merge, output_block):
                        continue
                    clock_paths = [
                        nx.shortest_path(graph, source, merge)
                        for source in source_blocks
                        if nx.has_path(graph, source, merge)
                    ]
                    if not clock_paths:
                        continue
                    clock_path = min(clock_paths, key=lambda path: (len(path), path))
                    output_path = tuple(nx.shortest_path(graph, merge, output_block))
                    controls = tuple(
                        sorted(
                            port
                            for port in topology.input_ports
                            if port != clock_port
                            and any(
                                topology.gate_blocks.get(net, frozenset())
                                & ({merge} | set(loop.blocks))
                                for net in families.nets_by_port[port]
                            )
                        )
                    )
                    result.append(
                        _ClockGate(
                            motif_id=f"clock-gate:{clock_port}:{output_port}",
                            clock_port=clock_port,
                            loop=loop,
                            merge_block=merge,
                            clock_path=tuple(clock_path),
                            output_path=output_path,
                            output_port=output_port,
                            control_ports=controls,
                        )
                    )
                    break
                if result and result[-1].clock_port == clock_port:
                    break
            if result and result[-1].clock_port == clock_port:
                break
    return tuple(result)


def _infer_net_roles(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
    mux_trees: tuple[_MuxTree, ...],
    clock_ports: tuple[str, ...],
    clock_gates: tuple[_ClockGate, ...],
) -> tuple[dict[str, set[SignalRole]], dict[str, float]]:
    """Infer overlapping signal roles from fanout and motif incidence."""

    roles: dict[str, set[SignalRole]] = {
        net.name: set() for net in topology.problem.nets
    }
    confidence = {net.name: 0.45 for net in topology.problem.nets}
    for drawing_net in topology.problem.nets:
        if drawing_net.role in {NetRole.POWER, NetRole.GROUND}:
            roles[drawing_net.name].add(SignalRole.SUPPLY)
            confidence[drawing_net.name] = 1.0

    for loop in loops:
        roles[loop.forward_net].add(SignalRole.STATE)
        roles[loop.feedback_net].update((SignalRole.STATE, SignalRole.FEEDBACK))
        confidence[loop.forward_net] = 0.96
        confidence[loop.feedback_net] = 0.98
    for item in outer_feedback:
        roles[item.net].update((SignalRole.STATE, SignalRole.FEEDBACK))
        confidence[item.net] = 0.98

    mux_control_ports = {port for tree in mux_trees for port in tree.control_ports}
    mux_data_ports = {port for tree in mux_trees for port in tree.leaf_ports.values()}
    for tree in mux_trees:
        roles[tree.root_net].add(SignalRole.DATA)
        for net_name in tree.graph.nodes:
            roles[net_name].add(SignalRole.DATA)
            confidence[net_name] = max(confidence[net_name], 0.95)

    loop_logic = {
        loop.forward_block
        for loop in loops
        if topology.blocks[loop.forward_block].kind != "inverter"
    }
    reset_ports: set[str] = set()
    for port in topology.input_ports:
        raw_loop_devices = [
            name
            for name in topology.gate_devices.get(port, ())
            if topology.block_by_device.get(name) in loop_logic
        ]
        kinds = {topology.problem.primitive(name).kind for name in raw_loop_devices}
        touched_loops = {
            loop.motif_id
            for loop in loops
            if any(
                topology.gate_blocks.get(net, frozenset()) & loop.blocks
                for net in families.nets_by_port[port]
            )
        }
        if (
            len(touched_loops) >= 2
            and DeviceKind.NMOS in kinds
            and DeviceKind.PMOS in kinds
        ):
            reset_ports.add(port)

    clock_gate_controls = {port for gate in clock_gates for port in gate.control_ports}
    for port in topology.input_ports:
        if port in clock_ports:
            role = SignalRole.CLOCK
            certainty = 0.96
        elif port in reset_ports:
            role = SignalRole.RESET
            certainty = 0.9
        elif port in mux_control_ports or port in clock_gate_controls:
            role = SignalRole.CONTROL
            certainty = 0.95
        elif families.inverters_by_port[port] and any(
            topology.gate_blocks.get(net, frozenset()) & loop_logic
            for net in families.nets_by_port[port]
        ):
            role = SignalRole.CONTROL
            certainty = 0.82
        else:
            role = SignalRole.DATA
            certainty = 0.82 if port in mux_data_ports else 0.7
        for net_name in families.nets_by_port[port]:
            roles[net_name].add(role)
            confidence[net_name] = max(confidence[net_name], certainty)

    for port in topology.output_ports:
        roles[port].add(SignalRole.DATA)
        confidence[port] = 0.95
    return roles, confidence


def _fused_logic_motifs(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
    roles: dict[str, set[SignalRole]],
    atomic_by_block: dict[str, str],
) -> tuple[SemanticMotif, ...]:
    """Recognize state gates that also implement input/control selection."""

    motifs: list[SemanticMotif] = []
    state_nets_by_loop = {
        loop.motif_id: frozenset((loop.forward_net, loop.feedback_net))
        for loop in loops
    }
    for loop in loops:
        block = topology.blocks[loop.forward_block]
        if block.kind == "inverter":
            continue
        other_state_nets = (
            set().union(
                *(
                    nets
                    for loop_id, nets in state_nets_by_loop.items()
                    if loop_id != loop.motif_id
                )
            )
            if len(loops) > 1
            else set()
        )
        cross_state = tuple(sorted(set(block.inputs) & other_state_nets))
        external_ports = tuple(
            sorted(
                port
                for port in topology.input_ports
                if set(block.inputs) & families.nets_by_port[port]
            )
        )
        if not cross_state or len(external_ports) < 3:
            continue
        conditioners = tuple(
            sorted(
                {
                    conditioner
                    for port in external_ports
                    for conditioner in families.inverters_by_port[port]
                    if conditioner not in loop.blocks
                }
            )
        )
        child_blocks = (loop.forward_block, *conditioners)
        devices = tuple(
            PrimitiveRef(name)
            for name in sorted(
                {
                    name
                    for block_name in child_blocks
                    for name in topology.blocks[block_name].members
                }
            )
        )
        conditioned_nets = tuple(
            sorted(
                net
                for port in external_ports
                for net in families.nets_by_port[port]
                if net != port and net in block.inputs
            )
        )
        motif_id = f"fused-selector:{loop.forward_block}"
        interfaces = tuple(
            MotifInterface(
                f"external_input:{index}",
                NetRef(port),
                InterfaceDirection.INPUT,
            )
            for index, port in enumerate(external_ports)
        ) + tuple(
            MotifInterface(
                f"state_feedback:{index}",
                NetRef(net),
                InterfaceDirection.INPUT,
            )
            for index, net in enumerate(cross_state)
        )
        bindings: list[RoleBinding] = [
            RoleBinding("local_state_loop", (MotifRef(loop.motif_id),)),
            RoleBinding(
                "external_inputs",
                tuple(PortRef(NetRef(port)) for port in external_ports),
            ),
            RoleBinding(
                "cross_state_feedback",
                tuple(NetRef(net) for net in cross_state),
            ),
        ]
        if conditioned_nets:
            bindings.append(
                RoleBinding(
                    "conditioned_controls",
                    tuple(NetRef(net) for net in conditioned_nets),
                )
            )
        control_ports = tuple(
            port
            for port in external_ports
            if SignalRole.CONTROL in roles[port]
            or SignalRole.CLOCK in roles[port]
            or SignalRole.RESET in roles[port]
        )
        if control_ports:
            bindings.append(
                RoleBinding(
                    "control_ports",
                    tuple(PortRef(NetRef(port)) for port in control_ports),
                )
            )
        motifs.append(
            SemanticMotif(
                motif_id=motif_id,
                kind="logic.fused_state_input_selector",
                devices=devices,
                children=tuple(
                    MotifRef(atomic_by_block[name]) for name in child_blocks
                ),
                interfaces=interfaces,
                bindings=tuple(bindings),
                confidence=0.88,
                evidence=(
                    SemanticEvidence(
                        _RECOGNIZER_NAME,
                        "fused.state_gate_with_cross_state_input",
                        (
                            MotifRef(atomic_by_block[loop.forward_block]),
                            *(NetRef(net) for net in cross_state),
                            *(PortRef(NetRef(port)) for port in external_ports),
                        ),
                        detail=(
                            f"logic block {loop.forward_block} participates in "
                            f"{loop.motif_id} and receives state from another loop"
                        ),
                    ),
                ),
            )
        )
    return tuple(motifs)


def _mux_motif(
    topology: _Topology,
    tree: _MuxTree,
    atomic_by_block: dict[str, str],
) -> SemanticMotif:
    """Build a nested semantic mux-tree motif."""

    child_blocks = tuple(
        dict.fromkeys(
            (
                *tree.leaf_blocks.values(),
                *tree.control_blocks,
                *tree.tg_blocks,
                tree.output_block,
            )
        )
    )
    devices = tuple(
        PrimitiveRef(name)
        for name in sorted(
            {
                name
                for block_name in child_blocks
                for name in topology.blocks[block_name].members
            }
        )
    )
    interfaces = (
        tuple(
            MotifInterface(
                f"data:{index}",
                NetRef(port),
                InterfaceDirection.INPUT,
            )
            for index, port in enumerate(sorted(tree.leaf_ports.values()))
        )
        + tuple(
            MotifInterface(
                f"select:{index}",
                NetRef(port),
                InterfaceDirection.INPUT,
            )
            for index, port in enumerate(tree.control_ports)
        )
        + (
            MotifInterface(
                "output", NetRef(tree.output_port), InterfaceDirection.OUTPUT
            ),
        )
    )
    return SemanticMotif(
        motif_id=tree.motif_id,
        kind="logic.transmission_gate_mux_tree",
        devices=devices,
        children=tuple(MotifRef(atomic_by_block[name]) for name in child_blocks),
        interfaces=interfaces,
        bindings=(
            RoleBinding(
                "data_leaves",
                tuple(
                    PortRef(NetRef(port)) for port in sorted(tree.leaf_ports.values())
                ),
            ),
            RoleBinding(
                "select_controls",
                tuple(PortRef(NetRef(port)) for port in tree.control_ports),
            ),
            *(
                RoleBinding(
                    f"controlled_stage:{index}",
                    (
                        PortRef(NetRef(port)),
                        *(
                            MotifRef(atomic_by_block[tg])
                            for tg in tree.tg_blocks
                            if tree.control_by_tg[tg] == port
                        ),
                    ),
                )
                for index, port in enumerate(tree.control_ports)
            ),
            RoleBinding("tree_root", (NetRef(tree.root_net),)),
            RoleBinding(
                "transmission_stages",
                tuple(MotifRef(atomic_by_block[name]) for name in tree.tg_blocks),
            ),
        ),
        confidence=0.99,
        evidence=(
            SemanticEvidence(
                _RECOGNIZER_NAME,
                "mux.rooted_binary_tg_tree",
                (
                    NetRef(tree.root_net),
                    MotifRef(atomic_by_block[tree.output_block]),
                    *(MotifRef(atomic_by_block[name]) for name in tree.tg_blocks),
                ),
                detail=(
                    f"root={tree.root_net}; leaves={len(tree.leaf_blocks)}; "
                    f"TG stages={len(tree.tg_blocks)}"
                ),
            ),
        ),
    )


def _clock_gate_motif(
    topology: _Topology,
    gate: _ClockGate,
    families: _PortFamilies,
    atomic_by_block: dict[str, str],
) -> SemanticMotif:
    """Build a latched clock-gate semantic motif."""

    child_blocks = tuple(
        dict.fromkeys(
            (
                *gate.clock_path,
                *gate.output_path,
                *(
                    block
                    for port in gate.control_ports
                    for block in families.inverters_by_port[port]
                ),
            )
        )
    )
    atom_children = tuple(
        MotifRef(atomic_by_block[name])
        for name in child_blocks
        if name not in gate.loop.blocks
    )
    children = (MotifRef(gate.loop.motif_id), *atom_children)
    device_names = {
        name
        for block_name in child_blocks
        for name in topology.blocks[block_name].members
    } | {
        name
        for block_name in gate.loop.blocks
        for name in topology.blocks[block_name].members
    }
    return SemanticMotif(
        motif_id=gate.motif_id,
        kind="clock.latched_gate",
        devices=tuple(PrimitiveRef(name) for name in sorted(device_names)),
        children=children,
        interfaces=(
            MotifInterface(
                "clock_input", NetRef(gate.clock_port), InterfaceDirection.INPUT
            ),
            *(
                MotifInterface(
                    f"control:{index}",
                    NetRef(port),
                    InterfaceDirection.INPUT,
                )
                for index, port in enumerate(gate.control_ports)
            ),
            MotifInterface(
                "clock_output", NetRef(gate.output_port), InterfaceDirection.OUTPUT
            ),
        ),
        bindings=(
            RoleBinding("latched_control", (MotifRef(gate.loop.motif_id),)),
            RoleBinding(
                "clock_backbone",
                tuple(MotifRef(atomic_by_block[name]) for name in gate.clock_path),
            ),
            RoleBinding(
                "output_gate",
                (MotifRef(atomic_by_block[gate.merge_block]),),
            ),
        ),
        confidence=0.93,
        evidence=(
            SemanticEvidence(
                _RECOGNIZER_NAME,
                "clock.latched_control_merges_with_clock_path",
                (
                    PortRef(NetRef(gate.clock_port)),
                    MotifRef(gate.loop.motif_id),
                    MotifRef(atomic_by_block[gate.merge_block]),
                    PortRef(NetRef(gate.output_port)),
                ),
                detail=(f"clock family and state loop converge at {gate.merge_block}"),
            ),
        ),
    )


def _state_chain_motifs(
    topology: _Topology,
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
    fused_motifs: tuple[SemanticMotif, ...],
) -> tuple[SemanticMotif, ...]:
    """Recognize forward-coupled state loops with an outer return edge."""

    if len(loops) < 2 or not outer_feedback:
        return ()
    loop_by_block = {block: loop for loop in loops for block in loop.blocks}
    forward_edges = [
        edge
        for edge in topology.analysis.edges
        if edge.source in loop_by_block
        and edge.target in loop_by_block
        and loop_by_block[edge.source] != loop_by_block[edge.target]
        and not any(
            edge.source == item.source
            and edge.target == item.target
            and edge.net == item.net
            for item in outer_feedback
        )
    ]
    if not forward_edges:
        return ()
    involved = tuple(
        sorted(
            {loop_by_block[edge.source].motif_id for edge in forward_edges}
            | {loop_by_block[edge.target].motif_id for edge in forward_edges}
        )
    )
    loop_lookup = {loop.motif_id: loop for loop in loops}
    fused_ids = tuple(motif.motif_id for motif in fused_motifs)
    devices = tuple(
        PrimitiveRef(name)
        for name in sorted(
            {
                name
                for loop_id in involved
                for block in loop_lookup[loop_id].blocks
                for name in topology.blocks[block].members
            }
            | {device.name for motif in fused_motifs for device in motif.devices}
        )
    )
    children = tuple(MotifRef(loop_id) for loop_id in involved) + tuple(
        MotifRef(motif_id) for motif_id in fused_ids
    )
    return (
        SemanticMotif(
            motif_id="state-chain:" + ":".join(involved),
            kind="memory.multi_phase_state_chain",
            devices=devices,
            children=children,
            bindings=(
                RoleBinding(
                    "state_stages", tuple(MotifRef(loop_id) for loop_id in involved)
                ),
                RoleBinding(
                    "outer_feedback",
                    tuple(NetRef(item.net) for item in outer_feedback),
                ),
            ),
            confidence=0.9,
            evidence=(
                SemanticEvidence(
                    _RECOGNIZER_NAME,
                    "state.forward_chain_with_outer_return",
                    (
                        *(MotifRef(loop_id) for loop_id in involved),
                        *(NetRef(edge.net) for edge in forward_edges),
                        *(NetRef(item.net) for item in outer_feedback),
                    ),
                ),
            ),
        ),
    )


def _feedback_relations(
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
    motif_ids: set[str],
) -> tuple[FeedbackRelation, ...]:
    """Build explicit local and outer semantic feedback relations."""

    relations: list[FeedbackRelation] = [
        FeedbackRelation(
            MotifRef(f"atom:{loop.feedback_block}"),
            MotifRef(f"atom:{loop.forward_block}"),
            NetRef(loop.feedback_net),
        )
        for loop in loops
    ]
    for item in outer_feedback:
        source: SemanticSubjectRef = MotifRef(item.source_loop)
        target: SemanticSubjectRef = MotifRef(item.target_loop)
        if item.source_loop not in motif_ids or item.target_loop not in motif_ids:
            continue
        relations.append(FeedbackRelation(source, target, NetRef(item.net)))
    return tuple(relations)


def _mux_relations(
    trees: tuple[_MuxTree, ...],
    atomic_by_block: dict[str, str],
) -> tuple[SemanticRelation, ...]:
    """Build data flows, control incidence, repetition, and tree symmetry."""

    relations: list[SemanticRelation] = []
    for tree in trees:
        for leaf in sorted(tree.leaf_blocks):
            node_path = nx.shortest_path(tree.graph, leaf, tree.root_net)
            tg_path = [
                tree.tg_by_edge[frozenset((left, right))]
                for left, right in nx.utils.pairwise(node_path)
            ]
            port = tree.leaf_ports[leaf]
            subjects: tuple[SemanticSubjectRef, ...] = (
                PortRef(NetRef(port)),
                MotifRef(atomic_by_block[tree.leaf_blocks[leaf]]),
                *(MotifRef(atomic_by_block[name]) for name in tg_path),
                MotifRef(atomic_by_block[tree.output_block]),
                PortRef(NetRef(tree.output_port)),
            )
            nets = (
                NetRef(port),
                *(NetRef(net) for net in node_path),
                NetRef(tree.output_port),
            )
            relations.append(
                FlowPath(
                    path_id=f"flow:{tree.motif_id}:{port}",
                    subjects=subjects,
                    nets=nets,
                    importance=100,
                )
            )
        leaf_refs = tuple(
            MotifRef(atomic_by_block[name])
            for name in sorted(tree.leaf_blocks.values())
        )
        if len(leaf_refs) >= 2:
            relations.append(RepetitionRelation(leaf_refs))
        tg_refs = tuple(MotifRef(atomic_by_block[name]) for name in tree.tg_blocks)
        if len(tg_refs) >= 2:
            relations.append(RepetitionRelation(tg_refs))
        symmetry_pairs: list[tuple[SemanticSubjectRef, SemanticSubjectRef]] = []
        distances = nx.single_source_shortest_path_length(tree.graph, tree.root_net)
        for parent in sorted(tree.graph):
            children = sorted(
                neighbor
                for neighbor in tree.graph.neighbors(parent)
                if distances[neighbor] > distances[parent]
            )
            if len(children) != 2:
                continue
            left, right = children
            symmetry_pairs.append((NetRef(left), NetRef(right)))
            left_tg = tree.tg_by_edge[frozenset((parent, left))]
            right_tg = tree.tg_by_edge[frozenset((parent, right))]
            symmetry_pairs.append(
                (
                    MotifRef(atomic_by_block[left_tg]),
                    MotifRef(atomic_by_block[right_tg]),
                )
            )
        if symmetry_pairs:
            relations.append(SymmetryRelation(tuple(symmetry_pairs)))
    return tuple(relations)


def _generic_flows(
    topology: _Topology,
    families: _PortFamilies,
    loops: tuple[_LocalLoop, ...],
    outer_feedback: tuple[_OuterFeedback, ...],
    mux_trees: tuple[_MuxTree, ...],
    clock_gates: tuple[_ClockGate, ...],
    roles: dict[str, set[SignalRole]],
    atomic_by_block: dict[str, str],
) -> tuple[FlowPath, ...]:
    """Build source-to-output narratives after removing semantic back edges."""

    if mux_trees:
        return ()
    graph = _oriented_graph(topology, loops, outer_feedback)
    edge_net = {pair: edges[0].net for pair, edges in topology.edges_by_pair.items()}
    output_blocks = {
        port: block.name
        for port in topology.output_ports
        for block in topology.blocks.values()
        if port in block.outputs
    }
    clock_gate_by_clock = {gate.clock_port: gate for gate in clock_gates}
    flows: list[FlowPath] = []
    for port in topology.input_ports:
        role_set = roles[port]
        is_clock_backbone = port in clock_gate_by_clock
        if SignalRole.DATA not in role_set and not is_clock_backbone:
            continue
        sources = [
            block.name for block in topology.blocks.values() if port in block.inputs
        ]
        for output_port, output_block in sorted(output_blocks.items()):
            paths: list[tuple[str, ...]] = []
            for source in sources:
                if not nx.has_path(graph, source, output_block):
                    continue
                paths.append(tuple(nx.shortest_path(graph, source, output_block)))
            if not paths:
                continue
            path = paths[0]
            for candidate in paths[1:]:
                if (candidate.__len__(), candidate) < (path.__len__(), path):
                    path = candidate
            relation = _flow_from_block_path(
                port,
                output_port,
                path,
                edge_net,
                atomic_by_block,
                importance=100 if is_clock_backbone else 92,
            )
            if relation is not None:
                flows.append(relation)
    return tuple(flows)


def _flow_from_block_path(
    input_port: str,
    output_port: str,
    path: tuple[str, ...],
    edge_net: dict[tuple[str, str], str],
    atomic_by_block: dict[str, str],
    *,
    importance: int,
) -> FlowPath | None:
    """Materialize one arity-correct flow relation from a block path."""

    internal_nets: list[NetRef] = []
    for left, right in nx.utils.pairwise(path):
        net = edge_net.get((left, right))
        if net is None:
            return None
        internal_nets.append(NetRef(net))
    subjects: tuple[SemanticSubjectRef, ...] = (
        PortRef(NetRef(input_port)),
        *(MotifRef(atomic_by_block[name]) for name in path),
        PortRef(NetRef(output_port)),
    )
    nets = (NetRef(input_port), *internal_nets, NetRef(output_port))
    return FlowPath(
        path_id=f"flow:{input_port}:{output_port}",
        subjects=subjects,
        nets=nets,
        importance=importance,
    )


def _control_relations(
    topology: _Topology,
    roles: dict[str, set[SignalRole]],
    atomic_by_block: dict[str, str],
) -> tuple[ControlRelation, ...]:
    """Connect every proven control-family net to its gated atomic motifs."""

    relations: list[ControlRelation] = []
    control_roles = {SignalRole.CONTROL, SignalRole.CLOCK, SignalRole.RESET}
    for net in sorted(roles):
        if not roles[net] & control_roles:
            continue
        targets = tuple(
            MotifRef(atomic_by_block[name])
            for name in sorted(topology.gate_blocks.get(net, frozenset()))
        )
        if targets:
            relations.append(ControlRelation(NetRef(net), targets))
    return tuple(relations)


def _state_relations(
    topology: _Topology,
    loops: tuple[_LocalLoop, ...],
    atomic_by_block: dict[str, str],
) -> tuple[SemanticRelation, ...]:
    """Describe repetition and complementary output symmetry of state loops."""

    relations: list[SemanticRelation] = []
    if len(loops) >= 2:
        relations.append(
            RepetitionRelation(tuple(MotifRef(loop.motif_id) for loop in loops))
        )
    for loop in loops:
        output_consumers = [
            block
            for block in topology.blocks.values()
            if block.kind == "inverter"
            and len(block.outputs) == 1
            and block.outputs[0] in topology.output_ports
            and block.inputs[0] in {loop.forward_net, loop.feedback_net}
        ]
        if len(output_consumers) == 2:
            left, right = sorted(output_consumers, key=lambda block: block.outputs[0])
            relations.append(
                SymmetryRelation(
                    (
                        (
                            MotifRef(atomic_by_block[left.name]),
                            MotifRef(atomic_by_block[right.name]),
                        ),
                    )
                )
            )
    return tuple(relations)


def _apply_flow_roles(
    relations: list[SemanticRelation],
    roles: dict[str, set[SignalRole]],
    confidence: dict[str, float],
) -> None:
    """Propagate the source narrative role along each selected flow."""

    for relation in relations:
        if not isinstance(relation, FlowPath) or not relation.nets:
            continue
        source_roles = roles[relation.nets[0].name]
        role = SignalRole.CLOCK if SignalRole.CLOCK in source_roles else SignalRole.DATA
        for net in relation.nets:
            roles[net.name].add(role)
            confidence[net.name] = max(confidence[net.name], 0.9)


def _net_semantics(
    problem: SchematicProblem,
    roles: dict[str, set[SignalRole]],
    confidence: dict[str, float],
) -> tuple[NetSemantics, ...]:
    """Finalize one complete, deterministic role record per source net."""

    role_order = {role: index for index, role in enumerate(SignalRole)}
    result: list[NetSemantics] = []
    for net in problem.nets:
        net_roles = roles[net.name]
        if not net_roles:
            net_roles.add(SignalRole.SUPPORT if not net.is_port else SignalRole.UNKNOWN)
        importance = max(
            (_role_importance(role) for role in net_roles),
            default=10,
        )
        result.append(
            NetSemantics(
                NetRef(net.name),
                tuple(sorted(net_roles, key=role_order.__getitem__)),
                importance,
                confidence[net.name],
            )
        )
    return tuple(result)


def _role_importance(role: SignalRole) -> int:
    """Return a stable visual importance for one semantic role."""

    return {
        SignalRole.DATA: 85,
        SignalRole.CONTROL: 68,
        SignalRole.CLOCK: 95,
        SignalRole.RESET: 88,
        SignalRole.STATE: 98,
        SignalRole.FEEDBACK: 96,
        SignalRole.SUPPORT: 15,
        SignalRole.BIAS: 45,
        SignalRole.SUPPLY: 30,
        SignalRole.UNKNOWN: 10,
    }[role]


def _root_motifs(motifs: tuple[SemanticMotif, ...]) -> tuple[MotifRef, ...]:
    """Return every motif not nested below another semantic motif."""

    child_ids = {child.motif_id for motif in motifs for child in motif.children}
    roots = tuple(
        MotifRef(motif.motif_id) for motif in motifs if motif.motif_id not in child_ids
    )
    if roots:
        return roots
    return (MotifRef(motifs[0].motif_id),) if motifs else ()

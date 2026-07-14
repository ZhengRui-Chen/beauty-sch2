"""Grammar-directed joint placement and routing realization.

The semantic and visual-program layers decide *what* the drawing should say.
This module is their deliberately mechanical executor: it lowers visual
combinators to grid geometry, reserves explicit feedback lanes, and asks the
existing obstacle-aware router to realize each connection representation.
It never reads or creates a legacy :class:`~beauty_sch.drawing.ir.Partition`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from beauty_sch.cdl import DeviceKind, NetRole

# Executor bridge: the visual grammar owns composition and representation
# choices, while these private helpers remain the proven low-level MOS geometry
# and port executors.  They can move behind a public drawing-executor API later
# without changing the VisualProgram contract.
from beauty_sch.drawing.algorithms import (
    AStarRouter,
    _label_side,
    _paths_from_edges,
    _place_ports,
    _place_structural_block,
    _route_junctions,
)
from beauty_sch.drawing.contracts import StageContext
from beauty_sch.drawing.costs import evaluate_scene_routing
from beauty_sch.drawing.ir import (
    DevicePlacement,
    DrawingStage,
    GridBounds,
    GridPoint,
    NetLabel,
    NetRoute,
    Orientation,
    PortPlacement,
    PortSide,
    SchematicProblem,
    SchematicState,
    WirePath,
    expand_path,
    route_pin_points,
    terminal_point,
)
from beauty_sch.drawing.rules import DrawingRuleSet
from beauty_sch.drawing.structure import StructuralBlock
from beauty_sch.visual.contracts import VisualContext, VisualStage
from beauty_sch.visual.program import (
    AtomNode,
    Axis,
    ComposeNode,
    CompositionOp,
    ConnectionEncoding,
    ConnectionIntent,
    Corridor,
    FeedbackNode,
    MirrorNode,
    ProgramNode,
    ProgramNodeBounds,
    ProgramNodeRef,
    RealizedDiagram,
    RepeatNode,
    VisualProgram,
    validate_visual_program,
)
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    DeviceTerminalRef,
    InterfaceDirection,
    MotifRef,
    SemanticMotif,
    SignalRole,
    TerminalRef,
)


@dataclass(frozen=True, slots=True)
class _LoweredNode:
    """One local-coordinate subtree produced by the grammar executor."""

    placements: tuple[DevicePlacement, ...]
    bounds: GridBounds
    node_bounds: tuple[ProgramNodeBounds, ...]
    horizontal_corridors: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _RoutingPolicy:
    """Net-level options passed from connection intent to the router."""

    force_wire_nets: frozenset[str]
    local_label_nets: frozenset[str]
    fully_labelled_nets: frozenset[str]
    hidden_nets: frozenset[str]
    partially_wired_terminals: tuple[tuple[str, tuple[str, ...]], ...]
    partially_labelled_terminals: tuple[tuple[str, tuple[str, ...]], ...]
    signal_priorities: tuple[tuple[str, int], ...]
    horizontal_corridors: tuple[tuple[str, int], ...]
    label_display_texts: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class GrammarJointSynthesizer:
    """Lower a visual program and route several deterministic joint candidates.

    The grammar fixes high-level relationships before geometry is generated.
    Feedback side changes therefore alter available whitespace and the A*
    corridor guide; connection encodings directly control physical wiring and
    local labels.  The result is a portfolio for a partition-free scene
    evaluator, not a locally selected weighted-cost winner.
    """

    horizontal_gap: int = 4
    vertical_gap: int = 3
    feedback_clearance: int = 4
    origin_margin: int = 5
    routing_orders: tuple[str, ...] = ("fanout", "local-first")
    adaptive_spacing: bool = True
    name: str = "grammar-joint"

    def __post_init__(self) -> None:
        """Reject geometry or search settings that cannot form a scene."""

        positive = {
            "horizontal_gap": self.horizontal_gap,
            "vertical_gap": self.vertical_gap,
            "feedback_clearance": self.feedback_clearance,
            "origin_margin": self.origin_margin,
        }
        invalid = sorted(name for name, value in positive.items() if value <= 0)
        if invalid:
            raise ValueError(
                "realizer geometry must be positive: " + ", ".join(invalid)
            )
        if not self.routing_orders:
            raise ValueError("routing_orders must contain at least one order")
        if len(set(self.routing_orders)) != len(self.routing_orders):
            raise ValueError("routing_orders must be unique")

    def synthesize(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        context: VisualContext,
    ) -> tuple[RealizedDiagram, ...]:
        """Jointly lower ``program`` and return one candidate per route order."""

        issues = validate_visual_program(program, semantic)
        if issues:
            evidence = "; ".join(
                f"{issue.code}@{issue.path}: {issue.message}" for issue in issues[:8]
            )
            if len(issues) > 8:
                evidence += f"; ... ({len(issues) - 8} more)"
            raise ValueError(f"cannot realize invalid visual program: {evidence}")

        if self.adaptive_spacing and any(
            motif.kind == "memory.local_state_loop" for motif in semantic.motifs
        ):
            return replace(
                self,
                horizontal_gap=max(5, self.horizontal_gap),
                vertical_gap=max(5, self.vertical_gap),
                adaptive_spacing=False,
            ).synthesize(semantic, program, context)

        nodes = {node.node_id: node for node in program.nodes}
        lowered = self._lower_node(
            semantic.source,
            semantic,
            nodes,
            program.root,
            context,
            trail=(),
        )
        lowered = _translate_lowered(
            lowered,
            dx=self.origin_margin - lowered.bounds.min_x,
            dy=self.origin_margin - lowered.bounds.min_y,
        )
        _require_unique_placements(lowered.placements)
        node_bounds = _require_unique_node_bounds(lowered.node_bounds)

        ports = _placed_ports(semantic.source, lowered.placements, lowered.bounds)
        placed = SchematicState(
            problem=semantic.source,
            stage=DrawingStage.PLACE,
            algorithm=self.name,
            placements=tuple(
                sorted(lowered.placements, key=lambda placement: placement.device)
            ),
            ports=ports,
        )
        policy = self._routing_policy(semantic, program, lowered)
        candidates: list[RealizedDiagram] = []
        for iteration, order in enumerate(self.routing_orders):
            routed = AStarRouter(
                use_net_labels=True,
                hide_bulk=True,
                local_label_nets=policy.local_label_nets,
                force_wire_nets=policy.force_wire_nets,
                signal_priorities=policy.signal_priorities,
                horizontal_corridors=policy.horizontal_corridors,
                seed_paths=_feedback_seed_paths(program, node_bounds, placed),
                explicit_wired_terminals=policy.partially_wired_terminals,
                explicit_labelled_terminals=policy.partially_labelled_terminals,
                label_display_texts=policy.label_display_texts,
                protected_points=_inverter_interface_clearance_points(
                    semantic,
                    placed,
                ),
                signal_order=order,
            ).route(
                placed,
                StageContext(
                    seed=context.seed,
                    rules=context.rules,
                ),
            )
            routes = _apply_explicit_encodings(routed, policy)
            routes = _normalize_inverter_input_interfaces(
                semantic,
                routed,
                routes,
                label_display_texts=dict(policy.label_display_texts),
                rules=context.rules,
            )
            realization_id = f"{program.program_id}:{order}"
            candidate = RealizedDiagram(
                problem=semantic.source,
                realization_id=realization_id,
                program_id=program.program_id,
                algorithm=f"{self.name}/{order}",
                placements=placed.placements,
                ports=placed.ports,
                routes=routes,
                node_bounds=node_bounds,
            )
            candidates.append(candidate)
            context.emit(
                stage=VisualStage.REALIZE,
                algorithm=self.name,
                iteration=iteration,
                artifact=candidate,
                parent_artifact_id=program.program_id,
            )
        return tuple(candidates)

    def _lower_node(
        self,
        problem: SchematicProblem,
        semantic: CircuitVisualIR,
        nodes: dict[str, ProgramNode],
        reference: ProgramNodeRef,
        context: VisualContext,
        *,
        trail: tuple[str, ...],
    ) -> _LoweredNode:
        """Recursively lower one node in local coordinates."""

        if reference.node_id in trail:
            cycle = " -> ".join((*trail, reference.node_id))
            raise ValueError(f"visual-program lowering cycle: {cycle}")
        try:
            node = nodes[reference.node_id]
        except KeyError as error:
            raise KeyError(
                f"unknown visual-program node {reference.node_id!r}"
            ) from error
        following_trail = (*trail, node.node_id)
        if isinstance(node, AtomNode):
            return self._lower_atom(problem, semantic, node, context)
        if isinstance(node, ComposeNode):
            children = tuple(
                self._lower_node(
                    problem,
                    semantic,
                    nodes,
                    child,
                    context,
                    trail=following_trail,
                )
                for child in node.children
            )
            return self._compose(node.node_id, children, node.operator)
        if isinstance(node, MirrorNode):
            left = self._lower_node(
                problem,
                semantic,
                nodes,
                node.left,
                context,
                trail=following_trail,
            )
            right = self._lower_node(
                problem,
                semantic,
                nodes,
                node.right,
                context,
                trail=following_trail,
            )
            mirrored_right = _reflect_lowered(right, node.axis)
            operator = (
                CompositionOp.HCHAIN
                if node.axis == Axis.VERTICAL
                else CompositionOp.VSTACK
            )
            return self._compose(node.node_id, (left, mirrored_right), operator)
        if isinstance(node, RepeatNode):
            children = tuple(
                self._lower_node(
                    problem,
                    semantic,
                    nodes,
                    child,
                    context,
                    trail=following_trail,
                )
                for child in node.instances
            )
            operator = (
                CompositionOp.HCHAIN
                if node.axis == Axis.HORIZONTAL
                else CompositionOp.VSTACK
            )
            return self._compose(node.node_id, children, operator)
        body = self._lower_node(
            problem,
            semantic,
            nodes,
            node.body,
            context,
            trail=following_trail,
        )
        return self._wrap_feedback(node, body)

    def _lower_atom(
        self,
        problem: SchematicProblem,
        semantic: CircuitVisualIR,
        node: AtomNode,
        context: VisualContext,
    ) -> _LoweredNode:
        """Lower one exact device-owning atom through the MOS executor bridge."""

        motif = (
            semantic.motif(node.subject.motif_id)
            if isinstance(node.subject, MotifRef)
            else None
        )
        members = tuple(device.name for device in node.owned_devices)
        block = _atom_structural_block(problem, node, motif, members)
        state = SchematicState(problem=problem)
        placements = _place_structural_block(
            state,
            block,
            x=0,
            geometry=context.rules.geometry,
            rules=context.rules,
        )
        if placements is None:
            placements = _fallback_atom_placements(problem, members, context)
        bounds = _placement_bounds(problem, placements)
        lowered = _LoweredNode(
            placements=placements,
            bounds=bounds,
            node_bounds=(
                ProgramNodeBounds(node=ProgramNodeRef(node.node_id), bounds=bounds),
            ),
        )
        lowered = _apply_atom_variant(lowered, node.variant)
        return _translate_lowered(
            lowered,
            dx=-lowered.bounds.min_x,
            dy=-lowered.bounds.min_y,
        )

    def _compose(
        self,
        node_id: str,
        children: tuple[_LoweredNode, ...],
        operator: CompositionOp,
    ) -> _LoweredNode:
        """Place child subtrees according to one composition operator."""

        if not children:
            raise ValueError(f"composition {node_id!r} has no children")
        normalized = tuple(
            _translate_lowered(
                child,
                dx=-child.bounds.min_x,
                dy=-child.bounds.min_y,
            )
            for child in children
        )
        positioned: list[_LoweredNode] = []
        if operator == CompositionOp.HCHAIN:
            height = max(child.bounds.height for child in normalized)
            cursor = 0
            for child in normalized:
                positioned.append(
                    _translate_lowered(
                        child,
                        dx=cursor,
                        dy=(height - child.bounds.height) // 2,
                    )
                )
                cursor += child.bounds.width + self.horizontal_gap
        elif operator == CompositionOp.VSTACK:
            width = max(child.bounds.width for child in normalized)
            cursor = 0
            for child in normalized:
                positioned.append(
                    _translate_lowered(
                        child,
                        dx=(width - child.bounds.width) // 2,
                        dy=cursor,
                    )
                )
                cursor += child.bounds.height + self.vertical_gap
        else:
            width = max(child.bounds.width for child in normalized)
            height = max(child.bounds.height for child in normalized)
            positioned.extend(
                _translate_lowered(
                    child,
                    dx=(width - child.bounds.width) // 2,
                    dy=(height - child.bounds.height) // 2,
                )
                for child in normalized
            )
        merged = _merge_lowered(tuple(positioned))
        parent_bounds = ProgramNodeBounds(
            node=ProgramNodeRef(node_id),
            bounds=merged.bounds,
        )
        return replace(
            merged,
            node_bounds=(*merged.node_bounds, parent_bounds),
        )

    def _wrap_feedback(
        self,
        node: FeedbackNode,
        body: _LoweredNode,
    ) -> _LoweredNode:
        """Reserve an explicit outer lane and attach its net corridor guide."""

        bounds = body.bounds
        if node.corridor in {Corridor.ABOVE, Corridor.OUTSIDE_TOP}:
            track_y = bounds.min_y - self.feedback_clearance
            wrapped_bounds = GridBounds(
                bounds.min_x,
                track_y,
                bounds.max_x,
                bounds.max_y,
            )
        elif node.corridor in {Corridor.BELOW, Corridor.OUTSIDE_BOTTOM}:
            track_y = bounds.max_y + self.feedback_clearance
            wrapped_bounds = GridBounds(
                bounds.min_x,
                bounds.min_y,
                bounds.max_x,
                track_y,
            )
        else:
            track_y = (bounds.min_y + bounds.max_y) // 2
            wrapped_bounds = bounds
        corridors = _merge_corridors(
            (*body.horizontal_corridors, (node.net.name, track_y))
        )
        return replace(
            body,
            bounds=wrapped_bounds,
            node_bounds=(
                *body.node_bounds,
                ProgramNodeBounds(
                    node=ProgramNodeRef(node.node_id),
                    bounds=wrapped_bounds,
                ),
            ),
            horizontal_corridors=corridors,
        )

    def _routing_policy(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        lowered: _LoweredNode,
    ) -> _RoutingPolicy:
        """Compile connection intent and feedback wrappers into router options."""

        by_net: dict[str, list[ConnectionIntent]] = defaultdict(list)
        for intent in program.connections:
            by_net[intent.net.name].append(intent)
        feedback_nets = {
            node.net.name for node in program.nodes if isinstance(node, FeedbackNode)
        }
        force_wire: set[str] = set(feedback_nets)
        local_labels: set[str] = set()
        fully_labelled: set[str] = set()
        hidden: set[str] = set()
        partial_wires: list[tuple[str, tuple[str, ...]]] = []
        partial_labels: list[tuple[str, tuple[str, ...]]] = []
        priorities: list[tuple[str, int]] = []
        for net_name, intents in sorted(by_net.items()):
            encodings = {intent.encoding for intent in intents}
            priorities.append((net_name, max(intent.importance for intent in intents)))
            if encodings <= {
                ConnectionEncoding.WIRE,
                ConnectionEncoding.BACKBONE,
                ConnectionEncoding.BUS,
            }:
                force_wire.add(net_name)
            if ConnectionEncoding.LOCAL_LABEL in encodings:
                local_labels.add(net_name)
                label_intents = tuple(
                    intent
                    for intent in intents
                    if intent.encoding == ConnectionEncoding.LOCAL_LABEL
                )
                if encodings == {ConnectionEncoding.LOCAL_LABEL}:
                    # The generic label pass first separates remote terminal
                    # groups.  Semantic normalization below then reconstructs
                    # recognized primitive-local glyphs (notably one centered
                    # common-gate interface per inverter) before evaluation.
                    fully_labelled.add(net_name)
                else:
                    wired_terminals = tuple(
                        sorted(
                            {
                                _terminal_key(terminal)
                                for intent in intents
                                if intent.encoding
                                in {
                                    ConnectionEncoding.WIRE,
                                    ConnectionEncoding.BACKBONE,
                                    ConnectionEncoding.BUS,
                                }
                                for terminal in intent.terminals
                            }
                        )
                    )
                    terminals = tuple(
                        sorted(
                            {
                                _terminal_key(terminal)
                                for intent in label_intents
                                for terminal in intent.terminals
                            }
                        )
                    )
                    partial_wires.append((net_name, wired_terminals))
                    partial_labels.append((net_name, terminals))
            if encodings == {ConnectionEncoding.LOCAL_SUPPLY}:
                fully_labelled.add(net_name)
            if encodings == {ConnectionEncoding.HIDDEN}:
                hidden.add(net_name)

        # Explicit feedback is always physical.  If a malformed plan also
        # labels that net, preserving the loop is safer and lets the semantic
        # scene validator report the representation conflict.
        local_labels.difference_update(feedback_nets)
        fully_labelled.difference_update(feedback_nets)
        partial_labels = [
            item for item in partial_labels if item[0] not in feedback_nets
        ]
        partial_wires = [item for item in partial_wires if item[0] not in feedback_nets]

        corridor_by_net = dict(lowered.horizontal_corridors)
        for net_name, intents in sorted(by_net.items()):
            explicit = tuple(
                intent.corridor
                for intent in intents
                if intent.corridor != Corridor.INLINE
            )
            if explicit and net_name not in corridor_by_net:
                corridor_by_net[net_name] = _corridor_y(
                    explicit[0],
                    lowered.bounds,
                    self.feedback_clearance,
                )
        return _RoutingPolicy(
            force_wire_nets=frozenset(force_wire - local_labels),
            local_label_nets=frozenset(local_labels),
            fully_labelled_nets=frozenset(fully_labelled),
            hidden_nets=frozenset(hidden),
            partially_wired_terminals=tuple(partial_wires),
            partially_labelled_terminals=tuple(partial_labels),
            signal_priorities=tuple(priorities),
            horizontal_corridors=tuple(sorted(corridor_by_net.items())),
            label_display_texts=tuple(
                sorted(_control_display_aliases(semantic).items())
            ),
        )


def _atom_structural_block(
    problem: SchematicProblem,
    node: AtomNode,
    motif: SemanticMotif | None,
    members: tuple[str, ...],
) -> StructuralBlock:
    """Adapt semantic atom metadata to the existing MOS block executor."""

    kind = _executor_block_kind(motif.kind if motif is not None else "primitive")
    inputs, outputs = _block_interfaces(problem, members, motif)
    return StructuralBlock(
        name=node.node_id,
        kind=kind,
        members=members,
        inputs=inputs,
        outputs=outputs,
        feedback=motif is not None and "feedback" in motif.kind.lower(),
        confidence=motif.confidence if motif is not None else 1.0,
    )


def _control_display_aliases(semantic: CircuitVisualIR) -> dict[str, str]:
    """Derive conventional phase names through recognized inverter chains."""

    eligible_roles = {SignalRole.CLOCK, SignalRole.CONTROL, SignalRole.RESET}
    aliases = {
        port: port
        for port in semantic.source.ports
        if set(semantic.semantics_for(port).roles) & eligible_roles
    }
    inverters = tuple(
        motif for motif in semantic.motifs if motif.kind == "logic.inverter"
    )
    for _iteration in range(len(inverters) + 1):
        changed = False
        for motif in inverters:
            inputs = tuple(
                interface.net.name
                for interface in motif.interfaces
                if interface.role.startswith("input:")
            )
            outputs = tuple(
                interface.net.name
                for interface in motif.interfaces
                if interface.role.startswith("output:")
            )
            if len(inputs) != 1 or len(outputs) != 1 or inputs[0] not in aliases:
                continue
            source_alias = aliases[inputs[0]]
            output_alias = (
                source_alias[:-1] if source_alias.endswith("B") else f"{source_alias}B"
            )
            if aliases.get(outputs[0]) == output_alias:
                continue
            aliases[outputs[0]] = output_alias
            changed = True
        if not changed:
            break
    return {
        net: alias
        for net, alias in aliases.items()
        if net not in semantic.source.ports and net != alias
    }


def _executor_block_kind(kind: str) -> str:
    """Map extensible semantic kind names to low-level block executors."""

    normalized = kind.lower().replace("-", "_")
    if "transmission_gate" in normalized or normalized.endswith(".tg"):
        return "transmission_gate"
    if "inverter" in normalized:
        return "inverter"
    if any(
        token in normalized
        for token in ("logic", "gate", "latch", "mux", "memory", "state")
    ):
        return "logic"
    return "primitive"


def _block_interfaces(
    problem: SchematicProblem,
    members: tuple[str, ...],
    motif: SemanticMotif | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return semantic interfaces, falling back to terminal-role inference."""

    if motif is not None and motif.interfaces:
        inputs = {
            interface.net.name
            for interface in motif.interfaces
            if interface.direction
            in {InterfaceDirection.INPUT, InterfaceDirection.BIDIRECTIONAL}
        }
        outputs = {
            interface.net.name
            for interface in motif.interfaces
            if interface.direction
            in {InterfaceDirection.OUTPUT, InterfaceDirection.BIDIRECTIONAL}
        }
        return tuple(sorted(inputs)), tuple(sorted(outputs))
    inferred_inputs: set[str] = set()
    inferred_outputs: set[str] = set()
    for member in members:
        primitive = problem.primitive(member)
        for pin in primitive.pins:
            try:
                role = problem.net(pin.net).role
            except KeyError:
                role = NetRole.SIGNAL
            if role in {NetRole.POWER, NetRole.GROUND}:
                continue
            if pin.terminal == "g":
                inferred_inputs.add(pin.net)
            elif pin.terminal in {"d", "s", "a", "c"}:
                inferred_outputs.add(pin.net)
    return tuple(sorted(inferred_inputs)), tuple(sorted(inferred_outputs))


def _fallback_atom_placements(
    problem: SchematicProblem,
    members: tuple[str, ...],
    context: VisualContext,
) -> tuple[DevicePlacement, ...]:
    """Place uncommon non-CMOS atoms without inventing semantic structure."""

    placements: list[DevicePlacement] = []
    pitch = context.rules.geometry.parallel_pitch
    for index, member in enumerate(members):
        primitive = problem.primitive(member)
        y = (
            context.rules.geometry.p_row
            if primitive.kind == DeviceKind.PMOS
            else context.rules.geometry.n_row
            if primitive.kind == DeviceKind.NMOS
            else context.rules.geometry.data_axis
        )
        placements.append(
            DevicePlacement(
                device=member,
                center=GridPoint(index * pitch, y),
            )
        )
    if not placements:
        raise ValueError("an atom must lower at least one device")
    return tuple(placements)


def _placement_bounds(
    problem: SchematicProblem,
    placements: tuple[DevicePlacement, ...],
) -> GridBounds:
    """Measure symbol geometry using both centers and electrical anchors."""

    points: list[GridPoint] = []
    for placement in placements:
        primitive = problem.primitive(placement.device)
        points.append(placement.center)
        points.extend(
            terminal_point(primitive, placement, pin.terminal) for pin in primitive.pins
        )
    if not points:
        raise ValueError("cannot measure an empty lowered atom")
    return GridBounds(
        min(point.x for point in points) - 1,
        min(point.y for point in points) - 1,
        max(point.x for point in points) + 1,
        max(point.y for point in points) + 1,
    )


def _placed_ports(
    problem: SchematicProblem,
    placements: tuple[DevicePlacement, ...],
    bounds: GridBounds,
) -> tuple[PortPlacement, ...]:
    """Run the conventional outward-facing port executor without partitions."""

    state = SchematicState(problem=problem, placements=placements)
    return _place_ports(
        state,
        right_x=bounds.max_x + 3,
        bottom_y=bounds.max_y + 3,
        placements=placements,
    )


def _translate_lowered(node: _LoweredNode, *, dx: int, dy: int) -> _LoweredNode:
    """Translate one complete lowered subtree."""

    return _LoweredNode(
        placements=tuple(
            replace(
                placement,
                center=GridPoint(placement.center.x + dx, placement.center.y + dy),
            )
            for placement in node.placements
        ),
        bounds=_translate_bounds(node.bounds, dx, dy),
        node_bounds=tuple(
            replace(item, bounds=_translate_bounds(item.bounds, dx, dy))
            for item in node.node_bounds
        ),
        horizontal_corridors=tuple(
            (net, corridor_y + dy) for net, corridor_y in node.horizontal_corridors
        ),
    )


def _translate_bounds(bounds: GridBounds, dx: int, dy: int) -> GridBounds:
    """Translate inclusive bounds."""

    return GridBounds(
        bounds.min_x + dx,
        bounds.min_y + dy,
        bounds.max_x + dx,
        bounds.max_y + dy,
    )


def _reflect_lowered(node: _LoweredNode, axis: Axis) -> _LoweredNode:
    """Reflect subtree coordinates, bounds, corridors, and MOS orientation."""

    return _LoweredNode(
        placements=tuple(
            replace(
                placement,
                center=_reflect_point(placement.center, node.bounds, axis),
                orientation=_reflect_orientation(placement.orientation, axis),
            )
            for placement in node.placements
        ),
        bounds=node.bounds,
        node_bounds=tuple(
            replace(item, bounds=_reflect_bounds(item.bounds, node.bounds, axis))
            for item in node.node_bounds
        ),
        horizontal_corridors=tuple(
            (
                net,
                corridor_y
                if axis == Axis.VERTICAL
                else node.bounds.min_y + node.bounds.max_y - corridor_y,
            )
            for net, corridor_y in node.horizontal_corridors
        ),
    )


def _reflect_point(point: GridPoint, bounds: GridBounds, axis: Axis) -> GridPoint:
    """Reflect one point about the selected center axis."""

    if axis == Axis.VERTICAL:
        return GridPoint(bounds.min_x + bounds.max_x - point.x, point.y)
    return GridPoint(point.x, bounds.min_y + bounds.max_y - point.y)


def _reflect_bounds(
    child: GridBounds,
    parent: GridBounds,
    axis: Axis,
) -> GridBounds:
    """Reflect descendant bounds inside a parent box."""

    if axis == Axis.VERTICAL:
        return GridBounds(
            parent.min_x + parent.max_x - child.max_x,
            child.min_y,
            parent.min_x + parent.max_x - child.min_x,
            child.max_y,
        )
    return GridBounds(
        child.min_x,
        parent.min_y + parent.max_y - child.max_y,
        child.max_x,
        parent.min_y + parent.max_y - child.min_y,
    )


def _reflect_orientation(orientation: Orientation, axis: Axis) -> Orientation:
    """Preserve terminal geometry while reflecting a MOS symbol."""

    vertical = {
        Orientation.NORMAL: Orientation.MIRROR_HORIZONTAL,
        Orientation.FLIP_VERTICAL: Orientation.ROTATE_180,
        Orientation.MIRROR_HORIZONTAL: Orientation.NORMAL,
        Orientation.ROTATE_180: Orientation.FLIP_VERTICAL,
        Orientation.ROTATE_90: Orientation.MIRROR_ROTATE_270,
        Orientation.ROTATE_270: Orientation.MIRROR_ROTATE_90,
        Orientation.MIRROR_ROTATE_90: Orientation.ROTATE_270,
        Orientation.MIRROR_ROTATE_270: Orientation.ROTATE_90,
    }
    horizontal = {
        Orientation.NORMAL: Orientation.FLIP_VERTICAL,
        Orientation.FLIP_VERTICAL: Orientation.NORMAL,
        Orientation.MIRROR_HORIZONTAL: Orientation.ROTATE_180,
        Orientation.ROTATE_180: Orientation.MIRROR_HORIZONTAL,
        Orientation.ROTATE_90: Orientation.MIRROR_ROTATE_90,
        Orientation.ROTATE_270: Orientation.MIRROR_ROTATE_270,
        Orientation.MIRROR_ROTATE_90: Orientation.ROTATE_90,
        Orientation.MIRROR_ROTATE_270: Orientation.ROTATE_270,
    }
    return vertical[orientation] if axis == Axis.VERTICAL else horizontal[orientation]


def _apply_atom_variant(node: _LoweredNode, variant: str) -> _LoweredNode:
    """Apply a small, explicit geometry variant selected by the planner."""

    normalized = variant.lower().replace("_", "-")
    if normalized == "default":
        return node
    if normalized in {
        "mirrored",
        "mirror-horizontal",
        "mirror-x",
        "mirror-vertical-axis",
    }:
        return _reflect_lowered(node, Axis.VERTICAL)
    if normalized in {
        "flip-vertical",
        "mirror-y",
        "mirror-horizontal-axis",
    }:
        return _reflect_lowered(node, Axis.HORIZONTAL)
    if normalized in {"rotate-180", "rotated-180"}:
        return _reflect_lowered(
            _reflect_lowered(node, Axis.VERTICAL),
            Axis.HORIZONTAL,
        )
    raise ValueError(f"unsupported atom geometry variant {variant!r}")


def _merge_lowered(children: tuple[_LoweredNode, ...]) -> _LoweredNode:
    """Merge positioned children and retain every descendant measurement."""

    placements = tuple(
        placement for child in children for placement in child.placements
    )
    _require_unique_placements(placements)
    min_x = min(child.bounds.min_x for child in children)
    min_y = min(child.bounds.min_y for child in children)
    max_x = max(child.bounds.max_x for child in children)
    max_y = max(child.bounds.max_y for child in children)
    return _LoweredNode(
        placements=placements,
        bounds=GridBounds(min_x, min_y, max_x, max_y),
        node_bounds=tuple(item for child in children for item in child.node_bounds),
        horizontal_corridors=_merge_corridors(
            tuple(
                corridor
                for child in children
                for corridor in child.horizontal_corridors
            )
        ),
    )


def _merge_corridors(
    corridors: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...]:
    """Deduplicate identical guides while preserving nested corridor order.

    One electrical state net can legitimately encode both a local latch return
    and an outer master/slave return.  Those are two branches of the same route,
    not contradictory constraints.  The final (outermost) guide remains last
    and is therefore the primary A* preference; the complete visual program is
    still available to the evaluator for checking both feedback narratives.
    """

    result: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for corridor in corridors:
        if corridor in seen:
            continue
        seen.add(corridor)
        result.append(corridor)
    return tuple(result)


def _require_unique_placements(
    placements: tuple[DevicePlacement, ...],
) -> None:
    """Reject a shared program subtree that realizes a device more than once."""

    names = tuple(placement.device for placement in placements)
    duplicates = sorted(name for name in set(names) if names.count(name) > 1)
    if duplicates:
        raise ValueError(
            "lowered program places devices more than once: " + ", ".join(duplicates)
        )


def _require_unique_node_bounds(
    bounds: tuple[ProgramNodeBounds, ...],
) -> tuple[ProgramNodeBounds, ...]:
    """Return deterministic node measurements and reject reused DAG subtrees."""

    by_node: dict[str, ProgramNodeBounds] = {}
    for item in bounds:
        node_id = item.node.node_id
        previous = by_node.get(node_id)
        if previous is not None and previous.bounds != item.bounds:
            raise ValueError(
                f"program node {node_id!r} was realized at multiple locations"
            )
        by_node[node_id] = item
    return tuple(by_node[node_id] for node_id in sorted(by_node))


def _terminal_key(terminal: TerminalRef) -> str:
    """Return the stable route-terminal identifier used by drawing IR."""

    if isinstance(terminal, DeviceTerminalRef):
        return f"{terminal.device.name}.{terminal.terminal}"
    return f"port:{terminal.net.name}"


def _corridor_y(
    corridor: Corridor,
    bounds: GridBounds,
    clearance: int,
) -> int:
    """Resolve one program-level corridor against realized root bounds."""

    if corridor == Corridor.ABOVE:
        return bounds.min_y
    if corridor == Corridor.OUTSIDE_TOP:
        return bounds.min_y - clearance
    if corridor == Corridor.BELOW:
        return bounds.max_y
    if corridor == Corridor.OUTSIDE_BOTTOM:
        return bounds.max_y + clearance
    return (bounds.min_y + bounds.max_y) // 2


def _apply_explicit_encodings(
    routed: SchematicState,
    policy: _RoutingPolicy,
) -> tuple[NetRoute, ...]:
    """Enforce full labels/hidden nets and complete partial-label fallbacks."""

    route_by_net = {route.net: route for route in routed.routes}
    partial = dict(policy.partially_labelled_terminals)
    routes: list[NetRoute] = []
    for net in routed.problem.nets:
        route = route_by_net.get(net.name, NetRoute(net=net.name, paths=()))
        if net.name in policy.hidden_nets:
            route = replace(
                route,
                paths=(),
                junctions=(),
                unrouted_terminals=(),
                labels=(),
                hidden_terminals=tuple(
                    terminal for terminal, _point in route_pin_points(routed, net.name)
                ),
            )
        elif net.name in policy.fully_labelled_nets:
            route = _fully_labelled_route(routed, route)
        elif net.name in partial:
            route = _add_missing_labels(routed, route, frozenset(partial[net.name]))
        routes.append(route)
    return tuple(routes)


def _inverter_interface_clearance_points(
    semantic: CircuitVisualIR,
    state: SchematicState,
) -> tuple[tuple[str, GridPoint], ...]:
    """Reserve the center and outward docking channel of every INV input.

    These are semantic keep-outs for *foreign* nets, not global obstacles: the
    inverter input net itself may use them.  Reserving the channel before A*
    routing prevents a later cleanup pass from discovering that the only
    centered label/tap location has already been consumed by an unrelated
    backbone.
    """

    protected: set[tuple[str, GridPoint]] = set()
    for motif in semantic.motifs:
        if motif.kind != "logic.inverter":
            continue
        input_nets = tuple(
            interface.net.name
            for interface in motif.interfaces
            if interface.direction == InterfaceDirection.INPUT
        )
        if len(input_nets) != 1:
            continue
        net = input_nets[0]
        gates = tuple(
            (
                terminal_point(
                    semantic.source.primitive(device.name),
                    state.placement(device.name),
                    "g",
                ),
                state.placement(device.name).center,
            )
            for device in motif.devices
            if semantic.source.primitive(device.name).kind
            in {DeviceKind.NMOS, DeviceKind.PMOS}
            and semantic.source.primitive(device.name).net_for("g") == net
        )
        if len(gates) != 2:
            continue
        first, second = (item[0] for item in gates)
        if first.x == second.x:
            center = GridPoint(first.x, round((first.y + second.y) / 2))
            average_device_x = round(sum(item[1].x for item in gates) / len(gates))
            docking_x = center.x + (-1 if center.x <= average_device_x else 1)
            protected.add((net, center))
            protected.update(
                (net, GridPoint(docking_x, y))
                for y in range(min(first.y, second.y) - 1, max(first.y, second.y) + 2)
            )
        elif first.y == second.y:
            center = GridPoint(round((first.x + second.x) / 2), first.y)
            average_device_y = round(sum(item[1].y for item in gates) / len(gates))
            docking_y = center.y + (-1 if center.y <= average_device_y else 1)
            protected.add((net, center))
            protected.update(
                (net, GridPoint(x, docking_y))
                for x in range(min(first.x, second.x) - 1, max(first.x, second.x) + 2)
            )
    return tuple(sorted(protected, key=lambda item: (item[0], item[1].x, item[1].y)))


def _normalize_inverter_input_interfaces(
    semantic: CircuitVisualIR,
    state: SchematicState,
    routes: tuple[NetRoute, ...],
    *,
    label_display_texts: dict[str, str],
    rules: DrawingRuleSet,
) -> tuple[NetRoute, ...]:
    """Realize every inverter input as one centered common-gate interface.

    An inverter is a visual primitive, even though CDL describes two MOS gate
    terminals.  Those terminals must therefore share one local gate bar and
    one midpoint entry.  Long-distance connectivity may still use labels, but
    a label is attached once to the primitive interface rather than once per
    transistor.  This normalization is semantic: it relies on recognized
    ``logic.inverter`` motifs and never guesses from instance or net names.
    """

    route_by_net = {route.net: route for route in routes}

    def ordered_routes() -> tuple[NetRoute, ...]:
        return tuple(route_by_net[net.name] for net in state.problem.nets)

    hard_violations = evaluate_scene_routing(
        replace(state, routes=ordered_routes()),
        rules,
    ).hard_violations
    for motif in semantic.motifs:
        if motif.kind != "logic.inverter":
            continue
        input_nets = tuple(
            interface.net.name
            for interface in motif.interfaces
            if interface.direction == InterfaceDirection.INPUT
        )
        if len(input_nets) != 1:
            continue
        net = input_nets[0]
        route = route_by_net.get(net)
        if route is None:
            continue
        gate_pins = tuple(
            (
                f"{device.name}.g",
                terminal_point(
                    semantic.source.primitive(device.name),
                    state.placement(device.name),
                    "g",
                ),
                state.placement(device.name).center,
            )
            for device in motif.devices
            if semantic.source.primitive(device.name).kind
            in {DeviceKind.NMOS, DeviceKind.PMOS}
            and semantic.source.primitive(device.name).net_for("g") == net
        )
        if len(gate_pins) != 2:
            continue
        proposal = _normalize_inverter_gate_pair(
            state,
            route,
            gate_pins,
            display_text=label_display_texts.get(net),
        )
        route_by_net[net] = proposal
        proposed_violations = evaluate_scene_routing(
            replace(state, routes=ordered_routes()),
            rules,
        ).hard_violations
        if len(proposed_violations) > len(hard_violations):
            route_by_net[net] = route
            continue
        hard_violations = proposed_violations
    return ordered_routes()


def _normalize_inverter_gate_pair(
    state: SchematicState,
    route: NetRoute,
    gate_pins: tuple[
        tuple[str, GridPoint, GridPoint],
        tuple[str, GridPoint, GridPoint],
    ],
    *,
    display_text: str | None,
) -> NetRoute:
    """Center one recognized complementary gate pair without global rerouting."""

    first = gate_pins[0][1]
    second = gate_pins[1][1]
    if first.x == second.x:
        ordered = sorted((first, second), key=lambda point: point.y)
        center = GridPoint(first.x, round((first.y + second.y) / 2))
        average_device_x = round(sum(item[2].x for item in gate_pins) / len(gate_pins))
        label_side = PortSide.LEFT if center.x <= average_device_x else PortSide.RIGHT
        bus = WirePath((ordered[0], ordered[1]))
        bus_axis = "vertical"
    elif first.y == second.y:
        ordered = sorted((first, second), key=lambda point: point.x)
        center = GridPoint(round((first.x + second.x) / 2), first.y)
        average_device_y = round(sum(item[2].y for item in gate_pins) / len(gate_pins))
        label_side = PortSide.TOP if center.y <= average_device_y else PortSide.BOTTOM
        bus = WirePath((ordered[0], ordered[1]))
        bus_axis = "horizontal"
    else:
        # A complementary pair whose gates are not aligned is not currently a
        # legal inverter glyph.  Leave it untouched so evaluation can expose
        # the placement problem instead of drawing a diagonal approximation.
        return route

    pair_points = {first, second}
    labels = tuple(label for label in route.labels if label.point not in pair_points)
    paths = list(route.paths)
    if not _path_contains_segment(tuple(paths), ordered[0], ordered[1]):
        paths.append(bus)

    graph = _path_adjacency(tuple(paths))
    pin_points = dict(route_pin_points(state, route.net))
    pair_keys = {item[0] for item in gate_pins}
    port_keys = {key for key in pin_points if key == f"port:{route.net}"}
    physically_touched = {key for key, point in pin_points.items() if point in graph}
    if (
        len(port_keys) == 1
        and physically_touched <= pair_keys | port_keys
        and port_keys <= physically_touched
    ):
        # This primitive is the sole physically wired consumer of its input.
        # Replace any endpoint-biased maze by the canonical publication glyph:
        # a common gate bar and a lead entering exactly at its midpoint.
        port_point = pin_points[next(iter(port_keys))]
        if bus_axis == "vertical":
            approach_x = center.x + (-2 if label_side == PortSide.LEFT else 2)
            lead_candidates = (
                port_point,
                GridPoint(approach_x, port_point.y),
                GridPoint(approach_x, center.y),
                center,
            )
        else:
            approach_y = center.y + (-2 if label_side == PortSide.TOP else 2)
            lead_candidates = (
                port_point,
                GridPoint(port_point.x, approach_y),
                GridPoint(center.x, approach_y),
                center,
            )
        lead_points = tuple(dict.fromkeys(lead_candidates))
        paths = [bus]
        if len(lead_points) >= 2:
            paths.append(WirePath(lead_points))
        graph = _path_adjacency(tuple(paths))

    # Electrical connectivity alone is insufficient: an external branch may
    # still enter the common gate bar at its PMOS/NMOS endpoint.  Rewrite only
    # the edges touching this local primitive boundary so every branch docks
    # on one short outward stub at the exact midpoint.  Geometry elsewhere on
    # the same net is preserved.
    bus_edges = set(expand_path(bus))
    bus_points = {point for edge in bus_edges for point in edge}
    all_edges = {edge for path in paths for edge in expand_path(path)}
    attachments: list[GridPoint] = []
    for edge in tuple(all_edges):
        inside = tuple(point in bus_points for point in edge)
        if sum(inside) != 1:
            continue
        all_edges.remove(edge)
        attachments.append(edge[0] if not inside[0] else edge[1])
    all_edges.update(bus_edges)
    if attachments:
        if bus_axis == "vertical":
            tap = GridPoint(
                center.x + (-1 if label_side == PortSide.LEFT else 1),
                center.y,
            )
            connector_points = tuple(
                (
                    outside,
                    GridPoint(tap.x, outside.y),
                    tap,
                    center,
                )
                for outside in attachments
            )
        else:
            tap = GridPoint(
                center.x,
                center.y + (-1 if label_side == PortSide.TOP else 1),
            )
            connector_points = tuple(
                (
                    outside,
                    GridPoint(outside.x, tap.y),
                    tap,
                    center,
                )
                for outside in attachments
            )
        for points in connector_points:
            normalized = tuple(dict.fromkeys(points))
            if len(normalized) >= 2:
                all_edges.update(expand_path(WirePath(normalized)))
    paths = list(_paths_from_edges(all_edges))
    graph = _path_adjacency(tuple(paths))

    local_anchors = {label.point for label in labels if label.text == route.net}
    local_anchors.update(
        point
        for key, point in pin_points.items()
        if key.startswith("port:") and point in graph
    )
    if route.labels and not any(
        _graph_points_connected(graph, center, anchor) for anchor in local_anchors
    ):
        labels = (
            *labels,
            NetLabel(
                point=center,
                text=route.net,
                side=label_side,
                display_text=display_text,
            ),
        )

    normalized_paths = tuple(paths)
    return replace(
        route,
        paths=normalized_paths,
        junctions=_route_junctions(normalized_paths),
        labels=labels,
    )


def _path_contains_segment(
    paths: tuple[WirePath, ...],
    first: GridPoint,
    second: GridPoint,
) -> bool:
    """Return whether paths cover every unit edge of one aligned segment."""

    expected = set(expand_path(WirePath((first, second))))
    actual = {edge for path in paths for edge in expand_path(path)}
    return expected <= actual


def _path_adjacency(
    paths: tuple[WirePath, ...],
) -> dict[GridPoint, set[GridPoint]]:
    """Build a small undirected graph for local interface normalization."""

    graph: dict[GridPoint, set[GridPoint]] = defaultdict(set)
    for path in paths:
        for left, right in expand_path(path):
            graph[left].add(right)
            graph[right].add(left)
    return graph


def _graph_points_connected(
    graph: dict[GridPoint, set[GridPoint]],
    start: GridPoint,
    target: GridPoint,
) -> bool:
    """Return whether two points share one physical route component."""

    if start == target:
        return True
    if start not in graph or target not in graph:
        return False
    pending = [start]
    visited = {start}
    while pending:
        point = pending.pop()
        for neighbor in graph[point]:
            if neighbor == target:
                return True
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return False


def _feedback_seed_paths(
    program: VisualProgram,
    node_bounds: tuple[ProgramNodeBounds, ...],
    placed: SchematicState,
) -> tuple[tuple[str, WirePath], ...]:
    """Materialize each reserved feedback lane as a required route seed.

    A state net can be both a short local latch return and a page-level outer
    return.  Horizontal seeds occupy grammar-reserved whitespace; the A*
    executor connects every seed component and real terminal while avoiding
    devices and foreign terminals.  The result therefore stays electrical
    geometry rather than a decorative post-render stroke.
    """

    bounds = {item.node.node_id: item.bounds for item in node_bounds}
    result: list[tuple[str, WirePath]] = []
    for node in program.nodes:
        if not isinstance(node, FeedbackNode) or node.corridor == Corridor.INLINE:
            continue
        body_bounds = bounds.get(node.body.node_id)
        wrapper_bounds = bounds.get(node.node_id)
        if body_bounds is None or wrapper_bounds is None:
            continue
        candidates = tuple(
            point
            for terminal, point in route_pin_points(placed, node.net.name)
            if not terminal.startswith("port:") and body_bounds.contains(point)
        )
        endpoints = _feedback_endpoints(candidates)
        if endpoints is None:
            continue
        left, right = endpoints
        corridor_y = (
            wrapper_bounds.min_y
            if node.corridor in {Corridor.ABOVE, Corridor.OUTSIDE_TOP}
            else wrapper_bounds.max_y
        )
        if left.x != right.x:
            result.append(
                (
                    node.net.name,
                    WirePath(
                        (
                            GridPoint(left.x, corridor_y),
                            GridPoint(right.x, corridor_y),
                        )
                    ),
                )
            )
    return tuple(result)


def _feedback_endpoints(
    candidates: tuple[GridPoint, ...],
) -> tuple[GridPoint, GridPoint] | None:
    """Choose the widest pair of real terminals for one feedback branch."""

    unique = tuple(dict.fromkeys(candidates))
    if len(unique) < 2:
        return None
    left = min(unique, key=lambda point: (point.x, point.y))
    right = max(unique, key=lambda point: (point.x, -point.y))
    if left == right:
        return None
    return left, right


def _fully_labelled_route(state: SchematicState, route: NetRoute) -> NetRoute:
    """Represent every visible terminal of one explicit label net locally."""

    hidden = set(route.hidden_terminals)
    labels: list[NetLabel] = []
    seen: set[GridPoint] = set()
    for terminal, point in route_pin_points(state, route.net):
        if terminal in hidden or point in seen:
            continue
        seen.add(point)
        labels.append(
            NetLabel(
                point=point,
                text=route.net,
                side=_label_side(state, terminal, point),
            )
        )
    return replace(
        route,
        paths=(),
        junctions=(),
        unrouted_terminals=(),
        labels=tuple(labels),
    )


def _add_missing_labels(
    state: SchematicState,
    route: NetRoute,
    terminals: frozenset[str],
) -> NetRoute:
    """Add declared local anchors when generic hybrid inference found none."""

    labels = list(route.labels)
    occupied = {(label.point, label.text) for label in labels}
    for terminal, point in route_pin_points(state, route.net):
        if terminal not in terminals or (point, route.net) in occupied:
            continue
        labels.append(
            NetLabel(
                point=point,
                text=route.net,
                side=_label_side(state, terminal, point),
            )
        )
        occupied.add((point, route.net))
    return replace(route, labels=tuple(labels))

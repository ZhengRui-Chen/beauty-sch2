"""Compile circuit semantics into coordinate-free visual grammar programs.

The planner never assigns coordinates and never creates mutually exclusive
partitions.  It chooses a visual narrative instead: main-flow columns,
vertically repeated branches, docked control logic, local state loops, outer
feedback corridors, and an explicit presentation encoding for each net.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from beauty_sch.cdl import NetRole
from beauty_sch.drawing.ir import SchematicProblem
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
    ProgramNodeRef,
    RepeatNode,
    VisualProgram,
    validate_visual_program,
)
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    DeviceTerminalRef,
    FeedbackRelation,
    FlowPath,
    MotifRef,
    NetRef,
    PortRef,
    PrimitiveRef,
    SemanticMotif,
    SignalRole,
    TerminalRef,
    validate_semantic_ir,
)


@dataclass(slots=True)
class _ProgramBuilder:
    """Small checked builder for one tree-shaped visual-program DAG."""

    semantic: CircuitVisualIR
    program_id: str
    variants: dict[str, str]
    nodes: list[ProgramNode] = field(default_factory=list)
    atoms: dict[str, ProgramNodeRef] = field(default_factory=dict)
    serial: int = 0

    def add_atoms(self, motifs: tuple[SemanticMotif, ...]) -> None:
        """Create one exact-owning atom for each atomic semantic motif."""

        for index, motif in enumerate(motifs):
            node_id = f"atom-{index:03d}"
            self.nodes.append(
                AtomNode(
                    node_id=node_id,
                    subject=MotifRef(motif.motif_id),
                    owned_devices=motif.devices,
                    variant=self.variants.get(motif.motif_id, "default"),
                )
            )
            self.atoms[motif.motif_id] = ProgramNodeRef(node_id)

    def compose(
        self,
        operator: CompositionOp,
        children: tuple[ProgramNodeRef, ...],
        *,
        label: str,
    ) -> ProgramNodeRef:
        """Compose at least two children and return the new reference."""

        if len(children) < 2:
            raise ValueError("compose requires at least two children")
        reference = self._reference(label)
        self.nodes.append(ComposeNode(reference.node_id, operator, children))
        return reference

    def repeat(
        self,
        instances: tuple[ProgramNodeRef, ...],
        axis: Axis,
        *,
        label: str,
    ) -> ProgramNodeRef:
        """Arrange at least two concrete instances with one repeated template."""

        if len(instances) < 2:
            raise ValueError("repeat requires at least two instances")
        reference = self._reference(label)
        self.nodes.append(RepeatNode(reference.node_id, instances, axis))
        return reference

    def mirror(
        self,
        left: ProgramNodeRef,
        right: ProgramNodeRef,
        axis: Axis,
        *,
        label: str,
    ) -> ProgramNodeRef:
        """Constrain two branches to mirrored visual treatment."""

        reference = self._reference(label)
        self.nodes.append(MirrorNode(reference.node_id, left, right, axis))
        return reference

    def feedback(
        self,
        body: ProgramNodeRef,
        net: str,
        corridor: Corridor,
        *,
        label: str,
    ) -> ProgramNodeRef:
        """Wrap one semantic body with a reserved feedback corridor."""

        reference = self._reference(label)
        self.nodes.append(FeedbackNode(reference.node_id, body, NetRef(net), corridor))
        return reference

    def _reference(self, label: str) -> ProgramNodeRef:
        """Return a deterministic fresh node reference."""

        self.serial += 1
        return ProgramNodeRef(f"{label}-{self.serial:03d}")


@dataclass(frozen=True, slots=True)
class _VisualUnit:
    """One atom or state-loop subtree used exactly once by the root grammar."""

    key: str
    reference: ProgramNodeRef
    atomic_motifs: frozenset[str]
    semantic_motif: str | None = None


@dataclass(frozen=True, slots=True)
class GrammarVisualPlanner:
    """Produce a small portfolio of semantic pretty-printing programs.

    The candidates differ at meaningful grammar choices rather than random
    coordinates: control logic may dock above or below the main narrative,
    local loops may return above or below their bodies, and an outer state
    return may use the opposite page edge.  The lexicographic evaluator chooses
    only after complete diagrams have been synthesized.
    """

    name: str = "semantic-pretty-printer"

    def plan(
        self,
        semantic: CircuitVisualIR,
        context: VisualContext,
    ) -> tuple[VisualProgram, ...]:
        """Compile one semantic interpretation into checked visual programs."""

        semantic_issues = validate_semantic_ir(semantic)
        if semantic_issues:
            evidence = "; ".join(
                f"{issue.code}@{issue.path}" for issue in semantic_issues[:8]
            )
            raise ValueError(f"cannot plan invalid semantic IR: {evidence}")

        atomic = _atomic_motifs(semantic)
        if not atomic:
            raise ValueError("semantic interpretation has no exact-cover atoms")

        has_mux = any(
            motif.kind == "logic.transmission_gate_mux_tree"
            for motif in semantic.motifs
        )
        has_state = any(
            motif.kind
            in {
                "memory.local_state_loop",
                "clock.latched_gate",
                "memory.multi_phase_state_chain",
            }
            for motif in semantic.motifs
        )
        specifications: tuple[tuple[str, bool, Corridor, Corridor | None], ...]
        if has_mux:
            specifications = (
                ("mux-controls-above", True, Corridor.ABOVE, None),
                ("mux-controls-below", False, Corridor.BELOW, None),
            )
        elif has_state:
            specifications = (
                (
                    "state-local-above-outer-below",
                    True,
                    Corridor.ABOVE,
                    Corridor.OUTSIDE_BOTTOM,
                ),
                (
                    "state-local-below-outer-above",
                    False,
                    Corridor.BELOW,
                    Corridor.OUTSIDE_TOP,
                ),
            )
        else:
            specifications = (
                ("flow-controls-above", True, Corridor.ABOVE, None),
                ("flow-controls-below", False, Corridor.BELOW, None),
            )

        programs: list[VisualProgram] = []
        for iteration, (
            suffix,
            controls_above,
            local_corridor,
            outer_corridor,
        ) in enumerate(specifications):
            program = self._build_program(
                semantic,
                atomic,
                suffix=suffix,
                controls_above=controls_above,
                local_corridor=local_corridor,
                outer_corridor=outer_corridor,
                mirror_alternating=iteration == 0,
            )
            issues = validate_visual_program(program, semantic)
            if issues:
                evidence = "; ".join(
                    f"{issue.code}@{issue.path}: {issue.message}"
                    for issue in issues[:8]
                )
                raise ValueError(f"planner produced an invalid program: {evidence}")
            programs.append(program)
            context.emit(
                stage=VisualStage.PLAN,
                algorithm=self.name,
                iteration=iteration,
                artifact=program,
                parent_artifact_id=semantic.interpretation_id,
            )
        return tuple(programs)

    def _build_program(
        self,
        semantic: CircuitVisualIR,
        atomic: tuple[SemanticMotif, ...],
        *,
        suffix: str,
        controls_above: bool,
        local_corridor: Corridor,
        outer_corridor: Corridor | None,
        mirror_alternating: bool,
    ) -> VisualProgram:
        """Build one complete grammar candidate."""

        variants = _alternating_variants(semantic, atomic, mirror_alternating)
        program_id = f"{semantic.interpretation_id}:{suffix}"
        builder = _ProgramBuilder(semantic, program_id, variants)
        builder.add_atoms(atomic)
        units, feedback_corridors = _semantic_units(
            semantic,
            builder,
            local_corridor,
        )
        main_units, docked_units = _main_and_docked_units(semantic, units)

        main = _flow_composition(builder, semantic, main_units)
        docked = _group_units(
            builder,
            docked_units,
            axis=Axis.HORIZONTAL,
            mirror_pairs=False,
            label="control-bank",
        )
        if main is None and docked is None:
            raise ValueError("visual program has no realizable semantic units")
        if main is None:
            assert docked is not None
            root = docked
        elif docked is None:
            root = main
        else:
            children = (docked, main) if controls_above else (main, docked)
            root = builder.compose(
                CompositionOp.VSTACK,
                children,
                label="dock-controls",
            )

        if outer_corridor is not None:
            outer_nets = _outer_feedback_nets(semantic)
            for index, net in enumerate(outer_nets):
                root = builder.feedback(
                    root,
                    net,
                    outer_corridor,
                    label=f"outer-feedback-{index}",
                )
                feedback_corridors[net] = outer_corridor

        connections = _connection_intents(semantic, feedback_corridors)
        return VisualProgram(
            program_id=program_id,
            interpretation_id=semantic.interpretation_id,
            root=root,
            nodes=tuple(builder.nodes),
            connections=connections,
        )


def _atomic_motifs(semantic: CircuitVisualIR) -> tuple[SemanticMotif, ...]:
    """Return the recognizer's non-overlapping electrical lowering atoms."""

    named = tuple(
        motif for motif in semantic.motifs if motif.motif_id.startswith("atom:")
    )
    if named:
        return tuple(sorted(named, key=lambda motif: motif.motif_id))

    # Compatibility for third-party recognizers: greedily accept leaf motifs
    # only when they form a disjoint cover.  Overlapping composite claims are
    # deliberately left in the semantic IR rather than forced into ownership.
    selected: list[SemanticMotif] = []
    covered: set[str] = set()
    for motif in sorted(semantic.motifs, key=lambda item: item.motif_id):
        devices = {device.name for device in motif.devices}
        if motif.children or not devices or devices & covered:
            continue
        selected.append(motif)
        covered.update(devices)
    expected = {primitive.name for primitive in semantic.source.primitives}
    if covered != expected:
        return ()
    return tuple(selected)


def _alternating_variants(
    semantic: CircuitVisualIR,
    atomic: tuple[SemanticMotif, ...],
    enabled: bool,
) -> dict[str, str]:
    """Mirror alternating repeated TG atoms in one candidate."""

    if not enabled:
        return {}
    repeated: set[str] = set()
    for relation in semantic.relations:
        subjects = getattr(relation, "subjects", ())
        motif_ids = [item.motif_id for item in subjects if isinstance(item, MotifRef)]
        if len(motif_ids) >= 2:
            repeated.update(motif_ids[1::2])
    tg_ids = {
        motif.motif_id for motif in atomic if motif.kind == "switch.transmission_gate"
    }
    return {motif_id: "mirrored" for motif_id in repeated & tg_ids}


def _semantic_units(
    semantic: CircuitVisualIR,
    builder: _ProgramBuilder,
    local_corridor: Corridor,
) -> tuple[tuple[_VisualUnit, ...], dict[str, Corridor]]:
    """Build local feedback subtrees, leaving all other atoms independent."""

    atom_to_loop: dict[str, str] = {}
    units: list[_VisualUnit] = []
    feedback_corridors: dict[str, Corridor] = {}
    loops = tuple(
        motif for motif in semantic.motifs if motif.kind == "memory.local_state_loop"
    )
    for loop_index, loop in enumerate(sorted(loops, key=lambda item: item.motif_id)):
        forward = _binding_motif_ids(loop, "forward_stage")
        feedback = _binding_motif_ids(loop, "feedback_stage")
        atomic_ids = tuple(dict.fromkeys((*forward, *feedback)))
        if len(atomic_ids) < 2 or any(item not in builder.atoms for item in atomic_ids):
            continue
        children = tuple(builder.atoms[item] for item in atomic_ids)
        body = builder.compose(
            CompositionOp.HCHAIN,
            children,
            label=f"state-loop-body-{loop_index}",
        )
        feedback_net = _binding_net_names(loop, "state_pair")[-1]
        reference = builder.feedback(
            body,
            feedback_net,
            local_corridor,
            label=f"local-feedback-{loop_index}",
        )
        feedback_corridors[feedback_net] = local_corridor
        for atomic_id in atomic_ids:
            atom_to_loop[atomic_id] = loop.motif_id
        units.append(
            _VisualUnit(
                key=f"loop:{loop.motif_id}",
                reference=reference,
                atomic_motifs=frozenset(atomic_ids),
                semantic_motif=loop.motif_id,
            )
        )

    for motif_id, reference in sorted(builder.atoms.items()):
        if motif_id in atom_to_loop:
            continue
        units.append(
            _VisualUnit(
                key=f"atom:{motif_id}",
                reference=reference,
                atomic_motifs=frozenset((motif_id,)),
                semantic_motif=motif_id,
            )
        )
    return tuple(units), feedback_corridors


def _main_and_docked_units(
    semantic: CircuitVisualIR,
    units: tuple[_VisualUnit, ...],
) -> tuple[tuple[_VisualUnit, ...], tuple[_VisualUnit, ...]]:
    """Separate main-flow/state units from visually docked support logic."""

    positions = _unit_flow_positions(semantic, units)
    state_units = {
        unit.key
        for unit in units
        if unit.semantic_motif is not None
        and _motif_kind(semantic, unit.semantic_motif) == "memory.local_state_loop"
    }
    main_keys = set(positions) | state_units
    if not main_keys:
        main_keys = {unit.key for unit in units}
    main = tuple(unit for unit in units if unit.key in main_keys)
    docked = tuple(unit for unit in units if unit.key not in main_keys)
    return main, docked


def _flow_composition(
    builder: _ProgramBuilder,
    semantic: CircuitVisualIR,
    units: tuple[_VisualUnit, ...],
) -> ProgramNodeRef | None:
    """Arrange main semantic units in monotone flow columns."""

    if not units:
        return None
    positions = _unit_flow_positions(semantic, units)
    fallback_start = max((max(values) for values in positions.values()), default=-1) + 1
    layers: dict[float, list[_VisualUnit]] = defaultdict(list)
    for fallback_index, unit in enumerate(units):
        values = positions.get(unit.key)
        key = (
            round(sum(values) / len(values), 3)
            if values
            else float(fallback_start + fallback_index)
        )
        layers[key].append(unit)

    columns: list[ProgramNodeRef] = []
    for layer_index, layer in enumerate(sorted(layers)):
        ordered = tuple(
            sorted(
                layers[layer],
                key=lambda unit: _unit_flow_rank(semantic, unit),
            )
        )
        column = _group_units(
            builder,
            ordered,
            axis=Axis.VERTICAL,
            mirror_pairs=True,
            label=f"flow-column-{layer_index}",
        )
        assert column is not None
        columns.append(column)
    if len(columns) == 1:
        return columns[0]
    return builder.compose(
        CompositionOp.HCHAIN,
        tuple(columns),
        label="main-flow",
    )


def _group_units(
    builder: _ProgramBuilder,
    units: tuple[_VisualUnit, ...],
    *,
    axis: Axis,
    mirror_pairs: bool,
    label: str,
) -> ProgramNodeRef | None:
    """Return one atom, mirrored pair, or repeated unit group."""

    references = tuple(unit.reference for unit in units)
    if not references:
        return None
    if len(references) == 1:
        return references[0]
    if len(references) == 2 and mirror_pairs:
        return builder.mirror(
            references[0],
            references[1],
            Axis.HORIZONTAL if axis == Axis.VERTICAL else Axis.VERTICAL,
            label=label,
        )
    return builder.repeat(references, axis, label=label)


def _unit_flow_positions(
    semantic: CircuitVisualIR,
    units: tuple[_VisualUnit, ...],
) -> dict[str, list[int]]:
    """Collect ordinal main-flow positions for every visual unit."""

    atom_to_unit = {atomic: unit.key for unit in units for atomic in unit.atomic_motifs}
    motif_to_unit = {
        unit.semantic_motif: unit.key
        for unit in units
        if unit.semantic_motif is not None
    }
    positions: dict[str, list[int]] = defaultdict(list)
    for relation in semantic.relations:
        if not isinstance(relation, FlowPath):
            continue
        ordinal = 0
        previous: str | None = None
        for subject in relation.subjects:
            if not isinstance(subject, MotifRef):
                continue
            key = atom_to_unit.get(subject.motif_id) or motif_to_unit.get(
                subject.motif_id
            )
            if key is None or key == previous:
                continue
            positions[key].append(ordinal)
            previous = key
            ordinal += 1
    return positions


def _unit_flow_rank(
    semantic: CircuitVisualIR,
    unit: _VisualUnit,
) -> tuple[int, int, str]:
    """Order parallel branches by source, then destination boundary ports."""

    ranks: list[tuple[int, int]] = []
    ports = semantic.source.ports
    for relation in semantic.relations:
        if not isinstance(relation, FlowPath):
            continue
        motif_ids = {
            subject.motif_id
            for subject in relation.subjects
            if isinstance(subject, MotifRef)
        }
        if not motif_ids & set(unit.atomic_motifs) and (
            unit.semantic_motif is None or unit.semantic_motif not in motif_ids
        ):
            continue
        boundary = tuple(
            subject.net.name
            for subject in relation.subjects
            if isinstance(subject, PortRef) and subject.net.name in ports
        )
        source_rank = ports.index(boundary[0]) if boundary else len(ports)
        target_rank = ports.index(boundary[-1]) if boundary else len(ports)
        ranks.append((source_rank, target_rank))
    if not ranks:
        return len(ports), len(ports), unit.key
    source, target = min(ranks)
    return source, target, unit.key


def _outer_feedback_nets(semantic: CircuitVisualIR) -> tuple[str, ...]:
    """Return only feedback relations that connect distinct state motifs."""

    result: list[str] = []
    for relation in semantic.relations:
        if not isinstance(relation, FeedbackRelation):
            continue
        if not isinstance(relation.source, MotifRef) or not isinstance(
            relation.target, MotifRef
        ):
            continue
        source_kind = _motif_kind(semantic, relation.source.motif_id)
        target_kind = _motif_kind(semantic, relation.target.motif_id)
        if source_kind == target_kind == "memory.local_state_loop":
            result.append(relation.net.name)
    return tuple(dict.fromkeys(result))


def _connection_intents(
    semantic: CircuitVisualIR,
    feedback_corridors: dict[str, Corridor],
) -> tuple[ConnectionIntent, ...]:
    """Choose wire, label, supply-symbol, or hidden representation per net."""

    intents: list[ConnectionIntent] = []
    for net in semantic.source.nets:
        terminals = _terminal_refs(semantic.source, net.name)
        if net.role in {NetRole.POWER, NetRole.GROUND}:
            if _is_bulk_only(semantic.source, net.name):
                intents.append(
                    ConnectionIntent(
                        NetRef(net.name),
                        terminals,
                        ConnectionEncoding.HIDDEN,
                        importance=5,
                    )
                )
            else:
                intents.append(
                    ConnectionIntent(
                        NetRef(net.name),
                        (),
                        ConnectionEncoding.LOCAL_SUPPLY,
                        importance=30,
                    )
                )
            continue

        semantics = semantic.semantics_for(net.name)
        roles = set(semantics.roles)
        corridor = feedback_corridors.get(net.name, Corridor.INLINE)
        if roles & {SignalRole.STATE, SignalRole.FEEDBACK, SignalRole.DATA}:
            encoding = ConnectionEncoding.WIRE
        elif roles & {SignalRole.CLOCK, SignalRole.CONTROL, SignalRole.RESET}:
            hybrid = _control_hybrid_intents(
                net.name,
                terminals,
                semantics.importance,
                corridor,
            )
            if hybrid:
                intents.extend(hybrid)
                continue
            encoding = (
                ConnectionEncoding.LOCAL_LABEL
                if len(terminals) >= 2
                and not _has_diffusion_terminal(semantic.source, net.name)
                else ConnectionEncoding.BACKBONE
            )
        elif len(terminals) >= 3 and not _has_diffusion_terminal(
            semantic.source, net.name
        ):
            encoding = ConnectionEncoding.LOCAL_LABEL
        else:
            encoding = ConnectionEncoding.WIRE
        intents.append(
            ConnectionIntent(
                NetRef(net.name),
                (),
                encoding,
                corridor=corridor,
                importance=semantics.importance,
            )
        )
    return tuple(intents)


def _control_hybrid_intents(
    net: str,
    terminals: tuple[TerminalRef, ...],
    importance: int,
    corridor: Corridor,
) -> tuple[ConnectionIntent, ...]:
    """Split an inverter-generated control into local wire plus remote labels.

    Diffusion terminals retain the short physical connection inside their
    generating motif, while all remote gate sinks use one virtual label group.
    The router adds one label to that local physical source path so the two
    encodings meet visually.  Data and state nets never call this helper.
    """

    diffusion = tuple(
        terminal
        for terminal in terminals
        if isinstance(terminal, DeviceTerminalRef)
        and terminal.terminal in {"d", "s", "a", "c"}
    )
    gates = tuple(
        terminal
        for terminal in terminals
        if isinstance(terminal, DeviceTerminalRef) and terminal.terminal == "g"
    )
    if not diffusion or not gates:
        return ()
    label_terminals = gates
    if len(label_terminals) < 2:
        return ()
    label_set = set(label_terminals)
    wire_terminals = tuple(
        terminal for terminal in terminals if terminal not in label_set
    )
    if not wire_terminals:
        return ()
    return (
        ConnectionIntent(
            NetRef(net),
            wire_terminals,
            ConnectionEncoding.BACKBONE,
            corridor=corridor,
            importance=importance,
        ),
        ConnectionIntent(
            NetRef(net),
            label_terminals,
            ConnectionEncoding.LOCAL_LABEL,
            corridor=corridor,
            importance=importance,
        ),
    )


def _terminal_refs(problem: SchematicProblem, net: str) -> tuple[TerminalRef, ...]:
    """Return every exact source terminal on one net."""

    result: list[TerminalRef] = [
        DeviceTerminalRef(PrimitiveRef(primitive.name), pin.terminal)
        for primitive in problem.primitives
        for pin in primitive.pins
        if pin.net == net
    ]
    if net in problem.ports:
        result.append(PortRef(NetRef(net)))
    return tuple(result)


def _is_bulk_only(problem: SchematicProblem, net: str) -> bool:
    """Return whether a rail is used exclusively as MOS body connectivity."""

    pins = tuple(
        pin
        for primitive in problem.primitives
        for pin in primitive.pins
        if pin.net == net
    )
    return bool(pins) and all(pin.terminal == "b" for pin in pins)


def _has_diffusion_terminal(problem: SchematicProblem, net: str) -> bool:
    """Return whether a net participates in source/drain data connectivity."""

    return any(
        pin.net == net and pin.terminal in {"d", "s", "a", "c"}
        for primitive in problem.primitives
        for pin in primitive.pins
    )


def _binding_motif_ids(motif: SemanticMotif, role: str) -> tuple[str, ...]:
    """Return motif references carried by one semantic role binding."""

    for binding in motif.bindings:
        if binding.role == role:
            return tuple(
                subject.motif_id
                for subject in binding.subjects
                if isinstance(subject, MotifRef)
            )
    return ()


def _binding_net_names(motif: SemanticMotif, role: str) -> tuple[str, ...]:
    """Return net references carried by one semantic role binding."""

    for binding in motif.bindings:
        if binding.role == role:
            return tuple(
                subject.name
                for subject in binding.subjects
                if isinstance(subject, NetRef)
            )
    return ()


def _motif_kind(semantic: CircuitVisualIR, motif_id: str) -> str | None:
    """Return a motif kind without turning missing plugin data into a crash."""

    try:
        return semantic.motif(motif_id).kind
    except KeyError:
        return None

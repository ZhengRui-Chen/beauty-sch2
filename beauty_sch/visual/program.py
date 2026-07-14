"""Coordinate-free visual programs and realized schematic scenes.

A :class:`VisualProgram` is a flat directed acyclic graph of visual
combinators.  It chooses reading order, symmetry, feedback corridors, and net
presentation without assigning coordinates.  A joint synthesizer lowers the
program to :class:`RealizedDiagram`, which deliberately has no legacy
partition/place/route stage marker.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from beauty_sch.cdl import NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    GridBounds,
    NetRoute,
    PortPlacement,
    SchematicProblem,
)
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    DeviceTerminalRef,
    MotifRef,
    NetRef,
    PortRef,
    PrimitiveRef,
    SemanticMotif,
    TerminalRef,
    ValidationIssue,
)

VISUAL_PROGRAM_SCHEMA_VERSION = 1
REALIZED_DIAGRAM_SCHEMA_VERSION = 1


def _require_identifier(value: str, label: str) -> None:
    """Raise ``ValueError`` when an identifier is empty or padded."""

    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, unpadded string")


@dataclass(frozen=True, slots=True, order=True)
class ProgramNodeRef:
    """Stable reference to one node in a flat visual-program DAG."""

    node_id: str

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "program node reference")


class CompositionOp(StrEnum):
    """Relative layout composition applied to child program nodes."""

    HCHAIN = "hchain"
    VSTACK = "vstack"
    OVERLAY = "overlay"


class Axis(StrEnum):
    """Logical axis used by symmetry and repetition combinators."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class Corridor(StrEnum):
    """Preferred region in which a semantic connection is presented."""

    INLINE = "inline"
    ABOVE = "above"
    BELOW = "below"
    OUTSIDE_TOP = "outside_top"
    OUTSIDE_BOTTOM = "outside_bottom"


class ConnectionEncoding(StrEnum):
    """Visual encoding selected for an electrical connection or subset."""

    WIRE = "wire"
    LOCAL_LABEL = "local_label"
    BACKBONE = "backbone"
    BUS = "bus"
    LOCAL_SUPPLY = "local_supply"
    HIDDEN = "hidden"


@dataclass(frozen=True, slots=True)
class AtomNode:
    """Lower one semantic motif or primitive to exactly owned devices."""

    node_id: str
    subject: MotifRef | PrimitiveRef
    owned_devices: tuple[PrimitiveRef, ...]
    variant: str = "default"

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "atom node id")
        _require_identifier(self.variant, "atom variant")


@dataclass(frozen=True, slots=True)
class ComposeNode:
    """Compose children horizontally, vertically, or in one visual region."""

    node_id: str
    operator: CompositionOp
    children: tuple[ProgramNodeRef, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "compose node id")


@dataclass(frozen=True, slots=True)
class MirrorNode:
    """Constrain two child diagrams to mirrored visual treatment."""

    node_id: str
    left: ProgramNodeRef
    right: ProgramNodeRef
    axis: Axis

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "mirror node id")


@dataclass(frozen=True, slots=True)
class FeedbackNode:
    """Wrap a body with one explicit semantic feedback corridor."""

    node_id: str
    body: ProgramNodeRef
    net: NetRef
    corridor: Corridor

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "feedback node id")


@dataclass(frozen=True, slots=True)
class RepeatNode:
    """Arrange concrete instances using one repeated relative template."""

    node_id: str
    instances: tuple[ProgramNodeRef, ...]
    axis: Axis

    def __post_init__(self) -> None:
        _require_identifier(self.node_id, "repeat node id")


type ProgramNode = AtomNode | ComposeNode | MirrorNode | FeedbackNode | RepeatNode


@dataclass(frozen=True, slots=True)
class ConnectionIntent:
    """Select a visual representation for all or part of one electrical net.

    An empty ``terminals`` tuple means every terminal on ``net``.  Non-empty
    intents for the same net must be disjoint and together cover every terminal,
    enabling checked hybrids such as a physical backbone plus remote labels.
    """

    net: NetRef
    terminals: tuple[TerminalRef, ...]
    encoding: ConnectionEncoding
    corridor: Corridor = Corridor.INLINE
    importance: int = 50


@dataclass(frozen=True, slots=True)
class VisualProgram:
    """One coordinate-free visual grammar plan for one semantic interpretation."""

    program_id: str
    interpretation_id: str
    root: ProgramNodeRef
    nodes: tuple[ProgramNode, ...]
    connections: tuple[ConnectionIntent, ...]
    schema_version: int = VISUAL_PROGRAM_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier(self.program_id, "program id")
        _require_identifier(self.interpretation_id, "program interpretation id")

    def node(self, node_id: str) -> ProgramNode:
        """Return a program node by stable id, or raise ``KeyError``."""

        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)


@dataclass(frozen=True, slots=True)
class ProgramNodeBounds:
    """Measured realized bounds of one visual-program node."""

    node: ProgramNodeRef
    bounds: GridBounds


@dataclass(frozen=True, slots=True)
class RealizedDiagram:
    """Jointly synthesized device, port, route, label, and hierarchy geometry."""

    problem: SchematicProblem
    realization_id: str
    program_id: str
    algorithm: str
    placements: tuple[DevicePlacement, ...]
    ports: tuple[PortPlacement, ...]
    routes: tuple[NetRoute, ...]
    node_bounds: tuple[ProgramNodeBounds, ...] = ()
    schema_version: int = REALIZED_DIAGRAM_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier(self.realization_id, "realization id")
        _require_identifier(self.program_id, "realization program id")
        _require_identifier(self.algorithm, "realization algorithm")

    def placement(self, device: str) -> DevicePlacement:
        """Return a device placement by source instance name."""

        for placement in self.placements:
            if placement.device == device:
                return placement
        raise KeyError(device)

    def port(self, net: str) -> PortPlacement:
        """Return a cell port placement by electrical net name."""

        for port in self.ports:
            if port.net == net:
                return port
        raise KeyError(net)


def validate_visual_program(
    program: VisualProgram,
    semantic: CircuitVisualIR,
) -> tuple[ValidationIssue, ...]:
    """Return all DAG, ownership, reference, and connection-intent violations."""

    issues: list[ValidationIssue] = []
    if program.schema_version != VISUAL_PROGRAM_SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                "schema.unsupported",
                "schema_version",
                f"expected {VISUAL_PROGRAM_SCHEMA_VERSION}, got "
                f"{program.schema_version}",
            )
        )
    if program.interpretation_id != semantic.interpretation_id:
        issues.append(
            ValidationIssue(
                "program.interpretation_mismatch",
                "interpretation_id",
                f"program names {program.interpretation_id!r}, semantic IR names "
                f"{semantic.interpretation_id!r}",
            )
        )

    primitive_names = {primitive.name for primitive in semantic.source.primitives}
    net_names = {net.name for net in semantic.source.nets}
    port_names = set(semantic.source.ports)
    motifs = {motif.motif_id: motif for motif in semantic.motifs}
    node_ids = {node.node_id for node in program.nodes}

    _report_duplicates(
        issues,
        tuple(node.node_id for node in program.nodes),
        "program.duplicate_node_id",
        "nodes",
    )
    if program.root.node_id not in node_ids:
        issues.append(
            ValidationIssue(
                "reference.unknown_program_node",
                "root",
                f"unknown root node {program.root.node_id!r}",
            )
        )

    ownership: dict[str, list[str]] = {}
    adjacency: dict[str, tuple[str, ...]] = {}
    for node_index, node in enumerate(program.nodes):
        path = f"nodes[{node_index}]"
        children = _program_node_children(node)
        adjacency[node.node_id] = tuple(child.node_id for child in children)
        _report_duplicate_refs(issues, children, f"{path}.children")
        for child_index, child in enumerate(children):
            if child.node_id == node.node_id:
                issues.append(
                    ValidationIssue(
                        "program.self_child",
                        f"{path}.children[{child_index}]",
                        "a program node cannot contain itself",
                    )
                )
            elif child.node_id not in node_ids:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_program_node",
                        f"{path}.children[{child_index}]",
                        f"unknown program node {child.node_id!r}",
                    )
                )

        if isinstance(node, AtomNode):
            _validate_atom(
                issues,
                node,
                primitive_names,
                motifs,
                ownership,
                path,
            )
        elif isinstance(node, ComposeNode):
            if len(node.children) < 2:
                issues.append(
                    ValidationIssue(
                        "program.short_composition",
                        f"{path}.children",
                        "a composition requires at least two children",
                    )
                )
        elif isinstance(node, MirrorNode):
            if node.left == node.right:
                issues.append(
                    ValidationIssue(
                        "program.mirror_same_child",
                        path,
                        "mirror children must differ",
                    )
                )
        elif isinstance(node, FeedbackNode):
            if node.net.name not in net_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_net",
                        f"{path}.net",
                        f"unknown feedback net {node.net.name!r}",
                    )
                )
        elif len(node.instances) < 2:
            issues.append(
                ValidationIssue(
                    "program.short_repetition",
                    f"{path}.instances",
                    "a repeat node requires at least two instances",
                )
            )

    _validate_program_graph(issues, program.root, adjacency)

    missing_devices = sorted(primitive_names - ownership.keys())
    if missing_devices:
        issues.append(
            ValidationIssue(
                "ownership.missing_primitives",
                "nodes",
                "primitives not owned by an atom: " + ", ".join(missing_devices),
            )
        )
    duplicate_owners = sorted(
        (device, owners) for device, owners in ownership.items() if len(owners) > 1
    )
    for device, owners in duplicate_owners:
        issues.append(
            ValidationIssue(
                "ownership.duplicate_primitive",
                "nodes",
                f"primitive {device!r} is owned by: {', '.join(sorted(owners))}",
            )
        )

    _validate_connection_intents(
        issues,
        program.connections,
        semantic.source,
        primitive_names,
        net_names,
        port_names,
    )
    return tuple(sorted(set(issues)))


def _validate_atom(
    issues: list[ValidationIssue],
    node: AtomNode,
    primitive_names: set[str],
    motifs: dict[str, SemanticMotif],
    ownership: dict[str, list[str]],
    path: str,
) -> None:
    """Validate one lowering atom and accumulate exact device ownership."""

    if not node.owned_devices:
        issues.append(
            ValidationIssue(
                "ownership.empty_atom",
                f"{path}.owned_devices",
                "an atom must own at least one source primitive",
            )
        )
    _report_duplicate_refs(issues, node.owned_devices, f"{path}.owned_devices")
    owned_names = {device.name for device in node.owned_devices}
    for device_index, device in enumerate(node.owned_devices):
        ownership.setdefault(device.name, []).append(node.node_id)
        if device.name not in primitive_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_primitive",
                    f"{path}.owned_devices[{device_index}]",
                    f"unknown primitive {device.name!r}",
                )
            )
    if isinstance(node.subject, PrimitiveRef):
        if node.subject.name not in primitive_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_primitive",
                    f"{path}.subject",
                    f"unknown primitive {node.subject.name!r}",
                )
            )
        if owned_names != {node.subject.name}:
            issues.append(
                ValidationIssue(
                    "ownership.primitive_atom_mismatch",
                    f"{path}.owned_devices",
                    "a primitive atom must own exactly its subject primitive",
                )
            )
        return

    motif = motifs.get(node.subject.motif_id)
    if motif is None:
        issues.append(
            ValidationIssue(
                "reference.unknown_motif",
                f"{path}.subject",
                f"unknown motif {node.subject.motif_id!r}",
            )
        )
        return
    motif_devices = {device.name for device in motif.devices}
    extras = sorted(owned_names - motif_devices)
    if extras:
        issues.append(
            ValidationIssue(
                "ownership.outside_motif",
                f"{path}.owned_devices",
                "atom owns devices outside its motif coverage: " + ", ".join(extras),
            )
        )


def _program_node_children(node: ProgramNode) -> tuple[ProgramNodeRef, ...]:
    """Return referenced child nodes for one program combinator."""

    if isinstance(node, AtomNode):
        return ()
    if isinstance(node, ComposeNode):
        return node.children
    if isinstance(node, MirrorNode):
        return (node.left, node.right)
    if isinstance(node, FeedbackNode):
        return (node.body,)
    return node.instances


def _validate_program_graph(
    issues: list[ValidationIssue],
    root: ProgramNodeRef,
    adjacency: dict[str, tuple[str, ...]],
) -> None:
    """Validate acyclicity and require every program node to be root-reachable."""

    status: dict[str, int] = {}
    reachable: set[str] = set()

    def visit(node_id: str, trail: tuple[str, ...]) -> None:
        reachable.add(node_id)
        state = status.get(node_id, 0)
        if state == 2:
            return
        if state == 1:
            cycle_start = trail.index(node_id) if node_id in trail else 0
            cycle = (*trail[cycle_start:], node_id)
            issues.append(
                ValidationIssue(
                    "program.cycle",
                    "nodes",
                    "visual-program cycle: " + " -> ".join(cycle),
                )
            )
            return
        status[node_id] = 1
        for child in adjacency.get(node_id, ()):
            if child in adjacency:
                visit(child, (*trail, node_id))
        status[node_id] = 2

    if root.node_id in adjacency:
        visit(root.node_id, ())
    orphaned = sorted(adjacency.keys() - reachable)
    if orphaned:
        issues.append(
            ValidationIssue(
                "program.unreachable_nodes",
                "nodes",
                "nodes unreachable from root: " + ", ".join(orphaned),
            )
        )


def _validate_connection_intents(
    issues: list[ValidationIssue],
    intents: tuple[ConnectionIntent, ...],
    problem: SchematicProblem,
    primitive_names: set[str],
    net_names: set[str],
    port_names: set[str],
) -> None:
    """Validate mixed wire/label presentation as an exact terminal cover."""

    by_net: dict[str, list[tuple[int, ConnectionIntent]]] = {}
    for intent_index, intent in enumerate(intents):
        path = f"connections[{intent_index}]"
        by_net.setdefault(intent.net.name, []).append((intent_index, intent))
        if intent.net.name not in net_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_net",
                    f"{path}.net",
                    f"unknown net {intent.net.name!r}",
                )
            )
        if isinstance(intent.importance, bool) or not 0 <= intent.importance <= 100:
            issues.append(
                ValidationIssue(
                    "value.invalid_importance",
                    f"{path}.importance",
                    f"expected an integer in [0, 100], got {intent.importance!r}",
                )
            )
        _report_duplicate_refs(issues, intent.terminals, f"{path}.terminals")
        if intent.encoding == ConnectionEncoding.HIDDEN and not intent.terminals:
            issues.append(
                ValidationIssue(
                    "connection.unbounded_hidden",
                    f"{path}.terminals",
                    "hidden presentation must identify explicit terminals",
                )
            )
        if (
            intent.encoding == ConnectionEncoding.LOCAL_LABEL
            and intent.terminals
            and len(intent.terminals) < 2
        ):
            issues.append(
                ValidationIssue(
                    "connection.short_label_group",
                    f"{path}.terminals",
                    "a local-label group requires at least two terminals",
                )
            )
        if intent.encoding == ConnectionEncoding.LOCAL_SUPPLY:
            try:
                role = problem.net(intent.net.name).role
            except KeyError:
                pass
            else:
                if role not in {NetRole.POWER, NetRole.GROUND}:
                    issues.append(
                        ValidationIssue(
                            "connection.non_supply_symbol",
                            f"{path}.encoding",
                            "local_supply is only valid for power or ground nets",
                        )
                    )
        for terminal_index, terminal in enumerate(intent.terminals):
            _validate_terminal_ref(
                issues,
                terminal,
                intent.net,
                problem,
                primitive_names,
                port_names,
                f"{path}.terminals[{terminal_index}]",
            )

    for net_name, net_intents in sorted(by_net.items()):
        if net_name not in net_names:
            continue
        all_terminal_intents = [
            index for index, intent in net_intents if not intent.terminals
        ]
        if len(net_intents) > 1 and all_terminal_intents:
            issues.append(
                ValidationIssue(
                    "connection.ambiguous_all_terminals",
                    f"connections[{all_terminal_intents[0]}]",
                    "an all-terminal intent cannot coexist with another intent "
                    f"for net {net_name!r}",
                )
            )
            continue
        if all_terminal_intents:
            continue

        expected = _terminal_refs_for_net(problem, net_name)
        owners: dict[TerminalRef, list[int]] = {}
        for intent_index, intent in net_intents:
            for terminal in intent.terminals:
                owners.setdefault(terminal, []).append(intent_index)
        duplicates = sorted(
            [
                (terminal, intent_indices)
                for terminal, intent_indices in owners.items()
                if len(intent_indices) > 1
            ],
            key=lambda item: repr(item[0]),
        )
        for terminal, intent_indices in duplicates:
            issues.append(
                ValidationIssue(
                    "connection.terminal_multiple_encodings",
                    "connections",
                    f"{terminal!r} has multiple encodings at indices "
                    + ", ".join(str(index) for index in intent_indices),
                )
            )
        missing = sorted(expected - owners.keys(), key=repr)
        if missing:
            issues.append(
                ValidationIssue(
                    "connection.incomplete_terminal_cover",
                    "connections",
                    f"net {net_name!r} omits terminals: "
                    + ", ".join(repr(item) for item in missing),
                )
            )


def _validate_terminal_ref(
    issues: list[ValidationIssue],
    terminal: TerminalRef,
    net: NetRef,
    problem: SchematicProblem,
    primitive_names: set[str],
    port_names: set[str],
    path: str,
) -> None:
    """Validate one typed terminal and its claimed electrical net."""

    if isinstance(terminal, PortRef):
        if terminal.net.name not in port_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_port",
                    path,
                    f"unknown cell port {terminal.net.name!r}",
                )
            )
        if terminal.net != net:
            issues.append(
                ValidationIssue(
                    "connection.port_net_mismatch",
                    path,
                    f"port {terminal.net.name!r} does not belong to net {net.name!r}",
                )
            )
        return

    if terminal.device.name not in primitive_names:
        issues.append(
            ValidationIssue(
                "reference.unknown_primitive",
                path,
                f"unknown primitive {terminal.device.name!r}",
            )
        )
        return
    primitive = problem.primitive(terminal.device.name)
    matched_pins = [pin for pin in primitive.pins if pin.terminal == terminal.terminal]
    if not matched_pins:
        issues.append(
            ValidationIssue(
                "reference.unknown_terminal",
                path,
                f"unknown terminal {terminal.device.name}.{terminal.terminal}",
            )
        )
    elif matched_pins[0].net != net.name:
        issues.append(
            ValidationIssue(
                "connection.terminal_net_mismatch",
                path,
                f"{terminal.device.name}.{terminal.terminal} belongs to "
                f"{matched_pins[0].net!r}, not {net.name!r}",
            )
        )


def _terminal_refs_for_net(
    problem: SchematicProblem, net_name: str
) -> set[TerminalRef]:
    """Return the exact source terminal set belonging to one electrical net."""

    result: set[TerminalRef] = {
        DeviceTerminalRef(PrimitiveRef(primitive.name), pin.terminal)
        for primitive in problem.primitives
        for pin in primitive.pins
        if pin.net == net_name
    }
    if net_name in problem.ports:
        result.add(PortRef(NetRef(net_name)))
    return result


def _report_duplicates(
    issues: list[ValidationIssue],
    values: tuple[str, ...],
    code: str,
    path: str,
) -> None:
    """Report duplicate string identifiers."""

    duplicates = sorted({value for value in values if values.count(value) > 1})
    for value in duplicates:
        issues.append(ValidationIssue(code, path, f"duplicate value {value!r}"))


def _report_duplicate_refs(
    issues: list[ValidationIssue], values: tuple[object, ...], path: str
) -> None:
    """Report duplicate immutable references."""

    duplicates = sorted(
        {value for value in values if values.count(value) > 1}, key=repr
    )
    for value in duplicates:
        issues.append(
            ValidationIssue(
                "reference.duplicate",
                path,
                f"duplicate reference {value!r}",
            )
        )

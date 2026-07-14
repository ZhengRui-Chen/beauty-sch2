"""Typed semantic IR for circuit-oriented visual synthesis.

The objects in this module describe what a circuit means to a schematic
reader.  They intentionally contain no placement coordinates, routed paths,
or mutually exclusive partitions.  Every semantic object instead refers back
to the immutable :class:`~beauty_sch.drawing.ir.SchematicProblem` source of
electrical truth through small, strongly typed references.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from beauty_sch.drawing.ir import SchematicProblem

SEMANTIC_IR_SCHEMA_VERSION = 1


def _require_identifier(value: str, label: str) -> None:
    """Raise ``ValueError`` when an identifier is empty or padded."""

    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, unpadded string")


@dataclass(frozen=True, slots=True, order=True)
class PrimitiveRef:
    """Stable reference to one primitive in the source circuit."""

    name: str

    def __post_init__(self) -> None:
        _require_identifier(self.name, "primitive reference")


@dataclass(frozen=True, slots=True, order=True)
class NetRef:
    """Stable reference to one electrical net in the source circuit."""

    name: str

    def __post_init__(self) -> None:
        _require_identifier(self.name, "net reference")


@dataclass(frozen=True, slots=True, order=True)
class PortRef:
    """Reference to the cell boundary port carried by ``net``."""

    net: NetRef


@dataclass(frozen=True, slots=True, order=True)
class MotifRef:
    """Stable reference to one semantic motif in an interpretation."""

    motif_id: str

    def __post_init__(self) -> None:
        _require_identifier(self.motif_id, "motif reference")


@dataclass(frozen=True, slots=True, order=True)
class DeviceTerminalRef:
    """Reference to one named primitive terminal."""

    device: PrimitiveRef
    terminal: str

    def __post_init__(self) -> None:
        _require_identifier(self.terminal, "terminal reference")


type SemanticSubjectRef = PrimitiveRef | NetRef | PortRef | MotifRef
type TerminalRef = DeviceTerminalRef | PortRef


class InterfaceDirection(StrEnum):
    """Logical direction of a motif interface."""

    INPUT = "input"
    OUTPUT = "output"
    BIDIRECTIONAL = "bidirectional"


class SignalRole(StrEnum):
    """Possibly overlapping human-facing roles of an electrical net."""

    DATA = "data"
    CONTROL = "control"
    CLOCK = "clock"
    RESET = "reset"
    STATE = "state"
    FEEDBACK = "feedback"
    SUPPORT = "support"
    BIAS = "bias"
    SUPPLY = "supply"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class MotifInterface:
    """Named net interface through which a semantic motif participates."""

    role: str
    net: NetRef
    direction: InterfaceDirection

    def __post_init__(self) -> None:
        _require_identifier(self.role, "motif interface role")


@dataclass(frozen=True, slots=True)
class RoleBinding:
    """Bind a motif-specific role to one or more semantic subjects."""

    role: str
    subjects: tuple[SemanticSubjectRef, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.role, "role binding")


@dataclass(frozen=True, slots=True)
class SemanticEvidence:
    """Traceable evidence supporting a recognizer's semantic claim."""

    recognizer: str
    rule: str
    subjects: tuple[SemanticSubjectRef, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.recognizer, "evidence recognizer")
        _require_identifier(self.rule, "evidence rule")


@dataclass(frozen=True, slots=True)
class SemanticMotif:
    """A nested or overlapping functional interpretation of source devices.

    ``devices`` is coverage, not ownership.  Several motifs may therefore
    mention the same primitive.  Exact one-time ownership is selected later by
    :class:`~beauty_sch.visual.program.AtomNode` instances in a visual program.
    ``kind`` is a namespaced plugin extension point such as
    ``"logic.inverter"`` or ``"memory.latch"``.
    """

    motif_id: str
    kind: str
    devices: tuple[PrimitiveRef, ...]
    children: tuple[MotifRef, ...] = ()
    interfaces: tuple[MotifInterface, ...] = ()
    bindings: tuple[RoleBinding, ...] = ()
    confidence: float = 0.0
    evidence: tuple[SemanticEvidence, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.motif_id, "motif id")
        _require_identifier(self.kind, "motif kind")


@dataclass(frozen=True, slots=True)
class FlowPath:
    """Ordered high-importance signal narrative through semantic subjects."""

    path_id: str
    subjects: tuple[SemanticSubjectRef, ...]
    nets: tuple[NetRef, ...]
    importance: int = 50

    def __post_init__(self) -> None:
        _require_identifier(self.path_id, "flow path id")


@dataclass(frozen=True, slots=True)
class FeedbackRelation:
    """A directed semantic feedback carried by ``net``."""

    source: SemanticSubjectRef
    target: SemanticSubjectRef
    net: NetRef


@dataclass(frozen=True, slots=True)
class SymmetryRelation:
    """Subject pairs that should receive corresponding visual treatment."""

    pairs: tuple[tuple[SemanticSubjectRef, SemanticSubjectRef], ...]


@dataclass(frozen=True, slots=True)
class RepetitionRelation:
    """Semantic subjects that instantiate one repeated circuit slice."""

    subjects: tuple[SemanticSubjectRef, ...]


@dataclass(frozen=True, slots=True)
class ControlRelation:
    """A control net and the semantic subjects whose behavior it governs."""

    control: NetRef
    targets: tuple[SemanticSubjectRef, ...]


type SemanticRelation = (
    FlowPath
    | FeedbackRelation
    | SymmetryRelation
    | RepetitionRelation
    | ControlRelation
)


@dataclass(frozen=True, slots=True)
class NetSemantics:
    """Human-facing roles, importance, and inference confidence for one net."""

    net: NetRef
    roles: tuple[SignalRole, ...]
    importance: int
    confidence: float


@dataclass(frozen=True, slots=True)
class CircuitVisualIR:
    """One complete semantic interpretation of a schematic problem.

    Alternative parses are represented by multiple ``CircuitVisualIR``
    instances returned by a recognizer.  This keeps each interpretation
    internally coherent while still allowing portfolio search.
    """

    source: SchematicProblem
    interpretation_id: str
    motifs: tuple[SemanticMotif, ...]
    relations: tuple[SemanticRelation, ...]
    net_semantics: tuple[NetSemantics, ...]
    roots: tuple[MotifRef, ...]
    schema_version: int = SEMANTIC_IR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier(self.interpretation_id, "interpretation id")

    def motif(self, motif_id: str) -> SemanticMotif:
        """Return a motif by stable id, or raise ``KeyError``."""

        for motif in self.motifs:
            if motif.motif_id == motif_id:
                return motif
        raise KeyError(motif_id)

    def semantics_for(self, net: str) -> NetSemantics:
        """Return visual semantics for ``net``, or raise ``KeyError``."""

        for item in self.net_semantics:
            if item.net.name == net:
                return item
        raise KeyError(net)


@dataclass(frozen=True, slots=True, order=True)
class ValidationIssue:
    """One deterministic, machine-readable IR validation issue."""

    code: str
    path: str
    message: str


def validate_semantic_ir(ir: CircuitVisualIR) -> tuple[ValidationIssue, ...]:
    """Return all reference, coverage, confidence, and hierarchy violations."""

    issues: list[ValidationIssue] = []
    if ir.schema_version != SEMANTIC_IR_SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                "schema.unsupported",
                "schema_version",
                f"expected {SEMANTIC_IR_SCHEMA_VERSION}, got {ir.schema_version}",
            )
        )

    primitive_names = {primitive.name for primitive in ir.source.primitives}
    net_names = {net.name for net in ir.source.nets}
    port_names = set(ir.source.ports)
    motif_ids = {motif.motif_id for motif in ir.motifs}

    _report_duplicates(
        issues,
        (primitive.name for primitive in ir.source.primitives),
        code="source.duplicate_primitive",
        path="source.primitives",
    )
    _report_duplicates(
        issues,
        (net.name for net in ir.source.nets),
        code="source.duplicate_net",
        path="source.nets",
    )
    _report_duplicates(
        issues,
        (motif.motif_id for motif in ir.motifs),
        code="motif.duplicate_id",
        path="motifs",
    )

    covered_devices: set[str] = set()
    child_ids: set[str] = set()
    for motif_index, motif in enumerate(ir.motifs):
        path = f"motifs[{motif_index}]"
        _validate_probability(issues, motif.confidence, f"{path}.confidence")
        _report_duplicate_refs(issues, motif.devices, f"{path}.devices")
        _report_duplicate_refs(issues, motif.children, f"{path}.children")
        for device_index, device in enumerate(motif.devices):
            covered_devices.add(device.name)
            if device.name not in primitive_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_primitive",
                        f"{path}.devices[{device_index}]",
                        f"unknown primitive {device.name!r}",
                    )
                )
        for child_index, child in enumerate(motif.children):
            child_ids.add(child.motif_id)
            if child.motif_id == motif.motif_id:
                issues.append(
                    ValidationIssue(
                        "hierarchy.self_child",
                        f"{path}.children[{child_index}]",
                        "a motif cannot contain itself",
                    )
                )
            elif child.motif_id not in motif_ids:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_motif",
                        f"{path}.children[{child_index}]",
                        f"unknown motif {child.motif_id!r}",
                    )
                )
        for interface_index, interface in enumerate(motif.interfaces):
            if interface.net.name not in net_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_net",
                        f"{path}.interfaces[{interface_index}].net",
                        f"unknown net {interface.net.name!r}",
                    )
                )
        _report_duplicates(
            issues,
            (interface.role for interface in motif.interfaces),
            code="motif.duplicate_interface_role",
            path=f"{path}.interfaces",
        )
        _report_duplicates(
            issues,
            (binding.role for binding in motif.bindings),
            code="motif.duplicate_binding_role",
            path=f"{path}.bindings",
        )
        for binding_index, binding in enumerate(motif.bindings):
            if not binding.subjects:
                issues.append(
                    ValidationIssue(
                        "binding.empty",
                        f"{path}.bindings[{binding_index}].subjects",
                        "a role binding must contain at least one subject",
                    )
                )
            _validate_subjects(
                issues,
                binding.subjects,
                primitive_names,
                net_names,
                port_names,
                motif_ids,
                f"{path}.bindings[{binding_index}].subjects",
            )
        for evidence_index, evidence in enumerate(motif.evidence):
            _validate_subjects(
                issues,
                evidence.subjects,
                primitive_names,
                net_names,
                port_names,
                motif_ids,
                f"{path}.evidence[{evidence_index}].subjects",
            )

    missing_coverage = sorted(primitive_names - covered_devices)
    if missing_coverage:
        issues.append(
            ValidationIssue(
                "coverage.missing_primitives",
                "motifs",
                "primitives absent from every motif: " + ", ".join(missing_coverage),
            )
        )

    _validate_motif_cycles(issues, ir.motifs, motif_ids)

    if not ir.roots:
        issues.append(
            ValidationIssue(
                "hierarchy.no_root",
                "roots",
                "an interpretation must expose at least one root motif",
            )
        )
    _report_duplicate_refs(issues, ir.roots, "roots")
    for root_index, root in enumerate(ir.roots):
        if root.motif_id not in motif_ids:
            issues.append(
                ValidationIssue(
                    "reference.unknown_motif",
                    f"roots[{root_index}]",
                    f"unknown motif {root.motif_id!r}",
                )
            )
        elif root.motif_id in child_ids:
            issues.append(
                ValidationIssue(
                    "hierarchy.root_is_child",
                    f"roots[{root_index}]",
                    f"root motif {root.motif_id!r} is also a child",
                )
            )

    _report_duplicates(
        issues,
        (item.net.name for item in ir.net_semantics),
        code="net_semantics.duplicate_net",
        path="net_semantics",
    )
    for net_index, item in enumerate(ir.net_semantics):
        path = f"net_semantics[{net_index}]"
        if item.net.name not in net_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_net",
                    f"{path}.net",
                    f"unknown net {item.net.name!r}",
                )
            )
        if not item.roles:
            issues.append(
                ValidationIssue(
                    "net_semantics.no_roles",
                    f"{path}.roles",
                    "net semantics must contain at least one role",
                )
            )
        _report_duplicate_refs(issues, item.roles, f"{path}.roles")
        _validate_importance(issues, item.importance, f"{path}.importance")
        _validate_probability(issues, item.confidence, f"{path}.confidence")

    flow_ids = [
        relation.path_id for relation in ir.relations if isinstance(relation, FlowPath)
    ]
    _report_duplicates(
        issues,
        flow_ids,
        code="relation.duplicate_flow_id",
        path="relations",
    )
    for relation_index, relation in enumerate(ir.relations):
        _validate_relation(
            issues,
            relation,
            primitive_names,
            net_names,
            port_names,
            motif_ids,
            f"relations[{relation_index}]",
        )

    return tuple(sorted(set(issues)))


def _validate_relation(
    issues: list[ValidationIssue],
    relation: SemanticRelation,
    primitive_names: set[str],
    net_names: set[str],
    port_names: set[str],
    motif_ids: set[str],
    path: str,
) -> None:
    """Validate one relation against source and motif symbol tables."""

    if isinstance(relation, FlowPath):
        if len(relation.subjects) < 2:
            issues.append(
                ValidationIssue(
                    "relation.short_flow",
                    f"{path}.subjects",
                    "a flow path requires at least two subjects",
                )
            )
        if len(relation.nets) != max(0, len(relation.subjects) - 1):
            issues.append(
                ValidationIssue(
                    "relation.flow_arity",
                    f"{path}.nets",
                    "a flow path must name one net between each subject pair",
                )
            )
        _validate_subjects(
            issues,
            relation.subjects,
            primitive_names,
            net_names,
            port_names,
            motif_ids,
            f"{path}.subjects",
        )
        _validate_net_refs(issues, relation.nets, net_names, f"{path}.nets")
        _validate_importance(issues, relation.importance, f"{path}.importance")
        return
    if isinstance(relation, FeedbackRelation):
        _validate_subjects(
            issues,
            (relation.source, relation.target),
            primitive_names,
            net_names,
            port_names,
            motif_ids,
            path,
        )
        if relation.source == relation.target:
            issues.append(
                ValidationIssue(
                    "relation.self_feedback",
                    path,
                    "feedback source and target must differ",
                )
            )
        _validate_net_refs(issues, (relation.net,), net_names, f"{path}.net")
        return
    if isinstance(relation, SymmetryRelation):
        if not relation.pairs:
            issues.append(
                ValidationIssue(
                    "relation.empty_symmetry",
                    f"{path}.pairs",
                    "a symmetry relation requires at least one pair",
                )
            )
        for pair_index, pair in enumerate(relation.pairs):
            _validate_subjects(
                issues,
                pair,
                primitive_names,
                net_names,
                port_names,
                motif_ids,
                f"{path}.pairs[{pair_index}]",
            )
            if pair[0] == pair[1]:
                issues.append(
                    ValidationIssue(
                        "relation.self_symmetry",
                        f"{path}.pairs[{pair_index}]",
                        "a subject cannot be symmetric with itself",
                    )
                )
        return
    if isinstance(relation, RepetitionRelation):
        if len(relation.subjects) < 2:
            issues.append(
                ValidationIssue(
                    "relation.short_repetition",
                    f"{path}.subjects",
                    "a repetition relation requires at least two subjects",
                )
            )
        _report_duplicate_refs(issues, relation.subjects, f"{path}.subjects")
        _validate_subjects(
            issues,
            relation.subjects,
            primitive_names,
            net_names,
            port_names,
            motif_ids,
            f"{path}.subjects",
        )
        return
    if not relation.targets:
        issues.append(
            ValidationIssue(
                "relation.empty_control_targets",
                f"{path}.targets",
                "a control relation requires at least one target",
            )
        )
    _validate_net_refs(issues, (relation.control,), net_names, f"{path}.control")
    _validate_subjects(
        issues,
        relation.targets,
        primitive_names,
        net_names,
        port_names,
        motif_ids,
        f"{path}.targets",
    )


def _validate_subjects(
    issues: list[ValidationIssue],
    subjects: tuple[SemanticSubjectRef, ...],
    primitive_names: set[str],
    net_names: set[str],
    port_names: set[str],
    motif_ids: set[str],
    path: str,
) -> None:
    """Validate a tuple of strongly typed semantic references."""

    for index, subject in enumerate(subjects):
        subject_path = f"{path}[{index}]"
        if isinstance(subject, PrimitiveRef):
            if subject.name not in primitive_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_primitive",
                        subject_path,
                        f"unknown primitive {subject.name!r}",
                    )
                )
        elif isinstance(subject, NetRef):
            if subject.name not in net_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_net",
                        subject_path,
                        f"unknown net {subject.name!r}",
                    )
                )
        elif isinstance(subject, PortRef):
            if subject.net.name not in port_names:
                issues.append(
                    ValidationIssue(
                        "reference.unknown_port",
                        subject_path,
                        f"unknown cell port {subject.net.name!r}",
                    )
                )
        elif subject.motif_id not in motif_ids:
            issues.append(
                ValidationIssue(
                    "reference.unknown_motif",
                    subject_path,
                    f"unknown motif {subject.motif_id!r}",
                )
            )


def _validate_net_refs(
    issues: list[ValidationIssue],
    refs: tuple[NetRef, ...],
    net_names: set[str],
    path: str,
) -> None:
    """Validate net references against a source symbol table."""

    for index, ref in enumerate(refs):
        if ref.name not in net_names:
            issues.append(
                ValidationIssue(
                    "reference.unknown_net",
                    f"{path}[{index}]",
                    f"unknown net {ref.name!r}",
                )
            )


def _validate_motif_cycles(
    issues: list[ValidationIssue],
    motifs: tuple[SemanticMotif, ...],
    motif_ids: set[str],
) -> None:
    """Report every back edge in the known portion of the motif hierarchy."""

    adjacency = {
        motif.motif_id: tuple(
            child.motif_id for child in motif.children if child.motif_id in motif_ids
        )
        for motif in motifs
    }
    status: dict[str, int] = {}

    def visit(motif_id: str, trail: tuple[str, ...]) -> None:
        state = status.get(motif_id, 0)
        if state == 2:
            return
        if state == 1:
            cycle_start = trail.index(motif_id) if motif_id in trail else 0
            cycle = (*trail[cycle_start:], motif_id)
            issues.append(
                ValidationIssue(
                    "hierarchy.cycle",
                    "motifs",
                    "motif hierarchy cycle: " + " -> ".join(cycle),
                )
            )
            return
        status[motif_id] = 1
        for child in adjacency.get(motif_id, ()):
            visit(child, (*trail, motif_id))
        status[motif_id] = 2

    for motif_id in sorted(adjacency):
        visit(motif_id, ())


def _validate_probability(
    issues: list[ValidationIssue], value: float, path: str
) -> None:
    """Validate a finite probability-like value."""

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        issues.append(
            ValidationIssue(
                "value.invalid_probability",
                path,
                f"expected a finite value in [0, 1], got {value!r}",
            )
        )


def _validate_importance(issues: list[ValidationIssue], value: int, path: str) -> None:
    """Validate a normalized integer importance level."""

    if isinstance(value, bool) or not 0 <= value <= 100:
        issues.append(
            ValidationIssue(
                "value.invalid_importance",
                path,
                f"expected an integer in [0, 100], got {value!r}",
            )
        )


def _report_duplicates(
    issues: list[ValidationIssue],
    values: Iterable[object],
    *,
    code: str,
    path: str,
) -> None:
    """Report duplicate hashable values from an iterable."""

    sequence = tuple(values)
    duplicates = sorted(
        {value for value in sequence if sequence.count(value) > 1}, key=repr
    )
    for value in duplicates:
        issues.append(ValidationIssue(code, path, f"duplicate value {value!r}"))


def _report_duplicate_refs(
    issues: list[ValidationIssue], values: tuple[object, ...], path: str
) -> None:
    """Report duplicate immutable references while retaining a stable path."""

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

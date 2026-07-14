"""Explicit typed JSON serialization for semantic visual-synthesis artifacts.

Every union member carries a stable ``kind`` tag and every public artifact has
an independent schema version.  The serializers are deliberately handwritten:
they preserve strong reference types, avoid leaking Python dataclass layout
into the file format, and provide canonical SHA256 identities for portfolio
lineage and deduplication.
"""

from __future__ import annotations

import hashlib
import json

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    DrawingNet,
    GridBounds,
    GridPoint,
    NetLabel,
    NetRoute,
    Orientation,
    PortPlacement,
    PortSide,
    Primitive,
    PrimitivePin,
    SchematicProblem,
    WirePath,
)
from beauty_sch.visual.contracts import (
    DiagramEvaluation,
    EvaluationFinding,
    EvaluationSubjectRef,
    EvaluationTier,
    TierEvaluation,
    VisualArtifact,
)
from beauty_sch.visual.program import (
    REALIZED_DIAGRAM_SCHEMA_VERSION,
    VISUAL_PROGRAM_SCHEMA_VERSION,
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
)
from beauty_sch.visual.semantic_ir import (
    SEMANTIC_IR_SCHEMA_VERSION,
    CircuitVisualIR,
    ControlRelation,
    DeviceTerminalRef,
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
    TerminalRef,
)

DIAGRAM_EVALUATION_SCHEMA_VERSION = 1

type JSONScalar = None | bool | int | float | str
type JSONValue = JSONScalar | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]


def canonical_json_digest(value: JSONValue) -> str:
    """Return SHA256 of deterministic UTF-8 JSON for ``value``."""

    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def artifact_to_dict(artifact: VisualArtifact) -> JSONObject:
    """Serialize any public visual-synthesis artifact to a tagged JSON object."""

    if isinstance(artifact, CircuitVisualIR):
        return circuit_visual_ir_to_dict(artifact)
    if isinstance(artifact, VisualProgram):
        return visual_program_to_dict(artifact)
    if isinstance(artifact, RealizedDiagram):
        return realized_diagram_to_dict(artifact)
    return diagram_evaluation_to_dict(artifact)


def artifact_from_dict(data: JSONObject) -> VisualArtifact:
    """Deserialize a tagged public visual-synthesis artifact."""

    kind = _expect_str(_required(data, "kind", "artifact"), "artifact.kind")
    if kind == "circuit_visual_ir":
        return circuit_visual_ir_from_dict(data)
    if kind == "visual_program":
        return visual_program_from_dict(data)
    if kind == "realized_diagram":
        return realized_diagram_from_dict(data)
    if kind == "diagram_evaluation":
        return diagram_evaluation_from_dict(data)
    raise ValueError(f"unknown visual artifact kind {kind!r}")


def artifact_digest(artifact: VisualArtifact) -> str:
    """Return the stable content digest of any public visual artifact."""

    return canonical_json_digest(artifact_to_dict(artifact))


def circuit_visual_ir_to_dict(ir: CircuitVisualIR) -> JSONObject:
    """Serialize a :class:`CircuitVisualIR` to its explicit JSON schema."""

    motifs: list[JSONValue] = [_motif_to_dict(motif) for motif in ir.motifs]
    relations: list[JSONValue] = [
        _relation_to_dict(relation) for relation in ir.relations
    ]
    net_semantics: list[JSONValue] = [
        _net_semantics_to_dict(item) for item in ir.net_semantics
    ]
    roots: list[JSONValue] = [_motif_ref_to_dict(root) for root in ir.roots]
    return {
        "kind": "circuit_visual_ir",
        "schema_version": ir.schema_version,
        "interpretation_id": ir.interpretation_id,
        "source": _problem_to_dict(ir.source),
        "motifs": motifs,
        "relations": relations,
        "net_semantics": net_semantics,
        "roots": roots,
    }


def circuit_visual_ir_from_dict(data: JSONObject) -> CircuitVisualIR:
    """Deserialize and type-check a :class:`CircuitVisualIR` JSON object."""

    _require_kind(data, "circuit_visual_ir", "circuit visual IR")
    schema_version = _expect_int(
        _required(data, "schema_version", "circuit visual IR"),
        "circuit_visual_ir.schema_version",
    )
    if schema_version != SEMANTIC_IR_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported semantic IR schema {schema_version}; "
            f"expected {SEMANTIC_IR_SCHEMA_VERSION}"
        )
    motifs = tuple(
        _motif_from_dict(_expect_object(item, "semantic motif"))
        for item in _expect_array(
            _required(data, "motifs", "circuit visual IR"),
            "circuit_visual_ir.motifs",
        )
    )
    relations = tuple(
        _relation_from_dict(_expect_object(item, "semantic relation"))
        for item in _expect_array(
            _required(data, "relations", "circuit visual IR"),
            "circuit_visual_ir.relations",
        )
    )
    semantics = tuple(
        _net_semantics_from_dict(_expect_object(item, "net semantics"))
        for item in _expect_array(
            _required(data, "net_semantics", "circuit visual IR"),
            "circuit_visual_ir.net_semantics",
        )
    )
    roots = tuple(
        _motif_ref_from_value(item)
        for item in _expect_array(
            _required(data, "roots", "circuit visual IR"),
            "circuit_visual_ir.roots",
        )
    )
    return CircuitVisualIR(
        source=_problem_from_dict(
            _expect_object(
                _required(data, "source", "circuit visual IR"),
                "circuit_visual_ir.source",
            )
        ),
        interpretation_id=_expect_str(
            _required(data, "interpretation_id", "circuit visual IR"),
            "circuit_visual_ir.interpretation_id",
        ),
        motifs=motifs,
        relations=relations,
        net_semantics=semantics,
        roots=roots,
        schema_version=schema_version,
    )


def circuit_visual_ir_digest(ir: CircuitVisualIR) -> str:
    """Return the canonical SHA256 digest of one semantic interpretation."""

    return canonical_json_digest(circuit_visual_ir_to_dict(ir))


def visual_program_to_dict(program: VisualProgram) -> JSONObject:
    """Serialize a coordinate-free :class:`VisualProgram`."""

    nodes: list[JSONValue] = [_program_node_to_dict(node) for node in program.nodes]
    connections: list[JSONValue] = [
        _connection_intent_to_dict(intent) for intent in program.connections
    ]
    return {
        "kind": "visual_program",
        "schema_version": program.schema_version,
        "program_id": program.program_id,
        "interpretation_id": program.interpretation_id,
        "root": _program_node_ref_to_dict(program.root),
        "nodes": nodes,
        "connections": connections,
    }


def visual_program_from_dict(data: JSONObject) -> VisualProgram:
    """Deserialize and type-check a :class:`VisualProgram` JSON object."""

    _require_kind(data, "visual_program", "visual program")
    schema_version = _expect_int(
        _required(data, "schema_version", "visual program"),
        "visual_program.schema_version",
    )
    if schema_version != VISUAL_PROGRAM_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported visual program schema {schema_version}; "
            f"expected {VISUAL_PROGRAM_SCHEMA_VERSION}"
        )
    return VisualProgram(
        program_id=_expect_str(
            _required(data, "program_id", "visual program"),
            "visual_program.program_id",
        ),
        interpretation_id=_expect_str(
            _required(data, "interpretation_id", "visual program"),
            "visual_program.interpretation_id",
        ),
        root=_program_node_ref_from_value(_required(data, "root", "visual program")),
        nodes=tuple(
            _program_node_from_dict(_expect_object(item, "program node"))
            for item in _expect_array(
                _required(data, "nodes", "visual program"),
                "visual_program.nodes",
            )
        ),
        connections=tuple(
            _connection_intent_from_dict(_expect_object(item, "connection intent"))
            for item in _expect_array(
                _required(data, "connections", "visual program"),
                "visual_program.connections",
            )
        ),
        schema_version=schema_version,
    )


def visual_program_digest(program: VisualProgram) -> str:
    """Return the canonical SHA256 digest of one visual program."""

    return canonical_json_digest(visual_program_to_dict(program))


def realized_diagram_to_dict(diagram: RealizedDiagram) -> JSONObject:
    """Serialize a jointly synthesized :class:`RealizedDiagram`."""

    placements: list[JSONValue] = [
        _placement_to_dict(placement) for placement in diagram.placements
    ]
    ports: list[JSONValue] = [_port_to_dict(port) for port in diagram.ports]
    routes: list[JSONValue] = [_route_to_dict(route) for route in diagram.routes]
    node_bounds: list[JSONValue] = [
        _node_bounds_to_dict(item) for item in diagram.node_bounds
    ]
    return {
        "kind": "realized_diagram",
        "schema_version": diagram.schema_version,
        "problem": _problem_to_dict(diagram.problem),
        "realization_id": diagram.realization_id,
        "program_id": diagram.program_id,
        "algorithm": diagram.algorithm,
        "placements": placements,
        "ports": ports,
        "routes": routes,
        "node_bounds": node_bounds,
    }


def realized_diagram_from_dict(data: JSONObject) -> RealizedDiagram:
    """Deserialize and type-check a :class:`RealizedDiagram` JSON object."""

    _require_kind(data, "realized_diagram", "realized diagram")
    schema_version = _expect_int(
        _required(data, "schema_version", "realized diagram"),
        "realized_diagram.schema_version",
    )
    if schema_version != REALIZED_DIAGRAM_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported realized diagram schema {schema_version}; "
            f"expected {REALIZED_DIAGRAM_SCHEMA_VERSION}"
        )
    return RealizedDiagram(
        problem=_problem_from_dict(
            _expect_object(
                _required(data, "problem", "realized diagram"),
                "realized_diagram.problem",
            )
        ),
        realization_id=_expect_str(
            _required(data, "realization_id", "realized diagram"),
            "realized_diagram.realization_id",
        ),
        program_id=_expect_str(
            _required(data, "program_id", "realized diagram"),
            "realized_diagram.program_id",
        ),
        algorithm=_expect_str(
            _required(data, "algorithm", "realized diagram"),
            "realized_diagram.algorithm",
        ),
        placements=tuple(
            _placement_from_dict(_expect_object(item, "device placement"))
            for item in _expect_array(
                _required(data, "placements", "realized diagram"),
                "realized_diagram.placements",
            )
        ),
        ports=tuple(
            _port_from_dict(_expect_object(item, "port placement"))
            for item in _expect_array(
                _required(data, "ports", "realized diagram"),
                "realized_diagram.ports",
            )
        ),
        routes=tuple(
            _route_from_dict(_expect_object(item, "net route"))
            for item in _expect_array(
                _required(data, "routes", "realized diagram"),
                "realized_diagram.routes",
            )
        ),
        node_bounds=tuple(
            _node_bounds_from_dict(_expect_object(item, "program node bounds"))
            for item in _expect_array(
                _required(data, "node_bounds", "realized diagram"),
                "realized_diagram.node_bounds",
            )
        ),
        schema_version=schema_version,
    )


def realized_diagram_digest(diagram: RealizedDiagram) -> str:
    """Return the canonical SHA256 digest of one realized diagram."""

    return canonical_json_digest(realized_diagram_to_dict(diagram))


def diagram_evaluation_to_dict(report: DiagramEvaluation) -> JSONObject:
    """Serialize a lexicographic :class:`DiagramEvaluation`."""

    tiers: list[JSONValue] = [_tier_to_dict(tier) for tier in report.tiers]
    return {
        "kind": "diagram_evaluation",
        "schema_version": DIAGRAM_EVALUATION_SCHEMA_VERSION,
        "realization_id": report.realization_id,
        "tiers": tiers,
    }


def diagram_evaluation_from_dict(data: JSONObject) -> DiagramEvaluation:
    """Deserialize and type-check a :class:`DiagramEvaluation` JSON object."""

    _require_kind(data, "diagram_evaluation", "diagram evaluation")
    schema_version = _expect_int(
        _required(data, "schema_version", "diagram evaluation"),
        "diagram_evaluation.schema_version",
    )
    if schema_version != DIAGRAM_EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported diagram evaluation schema {schema_version}; "
            f"expected {DIAGRAM_EVALUATION_SCHEMA_VERSION}"
        )
    return DiagramEvaluation(
        realization_id=_expect_str(
            _required(data, "realization_id", "diagram evaluation"),
            "diagram_evaluation.realization_id",
        ),
        tiers=tuple(
            _tier_from_dict(_expect_object(item, "tier evaluation"))
            for item in _expect_array(
                _required(data, "tiers", "diagram evaluation"),
                "diagram_evaluation.tiers",
            )
        ),
    )


def diagram_evaluation_digest(report: DiagramEvaluation) -> str:
    """Return the canonical SHA256 digest of one diagram evaluation."""

    return canonical_json_digest(diagram_evaluation_to_dict(report))


def _problem_to_dict(problem: SchematicProblem) -> JSONObject:
    """Serialize the immutable electrical source problem."""

    primitives: list[JSONValue] = [
        _primitive_to_dict(primitive) for primitive in problem.primitives
    ]
    nets: list[JSONValue] = [_drawing_net_to_dict(net) for net in problem.nets]
    ports: list[JSONValue] = list(problem.ports)
    return {
        "kind": "schematic_problem",
        "cell_name": problem.cell_name,
        "ports": ports,
        "primitives": primitives,
        "nets": nets,
    }


def _problem_from_dict(data: JSONObject) -> SchematicProblem:
    """Deserialize the immutable electrical source problem."""

    _require_kind(data, "schematic_problem", "schematic problem")
    return SchematicProblem(
        cell_name=_expect_str(
            _required(data, "cell_name", "schematic problem"),
            "schematic_problem.cell_name",
        ),
        ports=tuple(
            _expect_str(item, "schematic_problem.ports item")
            for item in _expect_array(
                _required(data, "ports", "schematic problem"),
                "schematic_problem.ports",
            )
        ),
        primitives=tuple(
            _primitive_from_dict(_expect_object(item, "primitive"))
            for item in _expect_array(
                _required(data, "primitives", "schematic problem"),
                "schematic_problem.primitives",
            )
        ),
        nets=tuple(
            _drawing_net_from_dict(_expect_object(item, "drawing net"))
            for item in _expect_array(
                _required(data, "nets", "schematic problem"),
                "schematic_problem.nets",
            )
        ),
    )


def _primitive_to_dict(primitive: Primitive) -> JSONObject:
    """Serialize one source primitive."""

    pins: list[JSONValue] = [
        {"terminal": pin.terminal, "net": pin.net} for pin in primitive.pins
    ]
    params: list[JSONValue] = [
        {"name": name, "value": value} for name, value in primitive.params
    ]
    return {
        "kind": "primitive",
        "name": primitive.name,
        "device_kind": primitive.kind.value,
        "model": primitive.model,
        "pins": pins,
        "params": params,
    }


def _primitive_from_dict(data: JSONObject) -> Primitive:
    """Deserialize one source primitive."""

    _require_kind(data, "primitive", "primitive")
    return Primitive(
        name=_expect_str(_required(data, "name", "primitive"), "primitive.name"),
        kind=DeviceKind(
            _expect_str(
                _required(data, "device_kind", "primitive"),
                "primitive.device_kind",
            )
        ),
        model=_expect_str(_required(data, "model", "primitive"), "primitive.model"),
        pins=tuple(
            PrimitivePin(
                terminal=_expect_str(
                    _required(raw, "terminal", "primitive pin"),
                    "primitive_pin.terminal",
                ),
                net=_expect_str(
                    _required(raw, "net", "primitive pin"), "primitive_pin.net"
                ),
            )
            for item in _expect_array(
                _required(data, "pins", "primitive"), "primitive.pins"
            )
            for raw in (_expect_object(item, "primitive pin"),)
        ),
        params=tuple(
            (
                _expect_str(
                    _required(raw, "name", "primitive parameter"),
                    "primitive_parameter.name",
                ),
                _expect_str(
                    _required(raw, "value", "primitive parameter"),
                    "primitive_parameter.value",
                ),
            )
            for item in _expect_array(
                _required(data, "params", "primitive"), "primitive.params"
            )
            for raw in (_expect_object(item, "primitive parameter"),)
        ),
    )


def _drawing_net_to_dict(net: DrawingNet) -> JSONObject:
    """Serialize source net metadata."""

    return {
        "kind": "drawing_net",
        "name": net.name,
        "role": net.role.value,
        "is_port": net.is_port,
    }


def _drawing_net_from_dict(data: JSONObject) -> DrawingNet:
    """Deserialize source net metadata."""

    _require_kind(data, "drawing_net", "drawing net")
    return DrawingNet(
        name=_expect_str(_required(data, "name", "drawing net"), "drawing_net.name"),
        role=NetRole(
            _expect_str(_required(data, "role", "drawing net"), "drawing_net.role")
        ),
        is_port=_expect_bool(
            _required(data, "is_port", "drawing net"), "drawing_net.is_port"
        ),
    )


def _motif_to_dict(motif: SemanticMotif) -> JSONObject:
    """Serialize one semantic motif."""

    devices: list[JSONValue] = [
        _primitive_ref_to_dict(device) for device in motif.devices
    ]
    children: list[JSONValue] = [_motif_ref_to_dict(child) for child in motif.children]
    interfaces: list[JSONValue] = [
        _motif_interface_to_dict(interface) for interface in motif.interfaces
    ]
    bindings: list[JSONValue] = [
        _role_binding_to_dict(binding) for binding in motif.bindings
    ]
    evidence: list[JSONValue] = [
        _semantic_evidence_to_dict(item) for item in motif.evidence
    ]
    return {
        "kind": "semantic_motif",
        "motif_id": motif.motif_id,
        "motif_kind": motif.kind,
        "devices": devices,
        "children": children,
        "interfaces": interfaces,
        "bindings": bindings,
        "confidence": motif.confidence,
        "evidence": evidence,
    }


def _motif_from_dict(data: JSONObject) -> SemanticMotif:
    """Deserialize one semantic motif."""

    _require_kind(data, "semantic_motif", "semantic motif")
    return SemanticMotif(
        motif_id=_expect_str(
            _required(data, "motif_id", "semantic motif"),
            "semantic_motif.motif_id",
        ),
        kind=_expect_str(
            _required(data, "motif_kind", "semantic motif"),
            "semantic_motif.motif_kind",
        ),
        devices=tuple(
            _primitive_ref_from_value(item)
            for item in _expect_array(
                _required(data, "devices", "semantic motif"),
                "semantic_motif.devices",
            )
        ),
        children=tuple(
            _motif_ref_from_value(item)
            for item in _expect_array(
                _required(data, "children", "semantic motif"),
                "semantic_motif.children",
            )
        ),
        interfaces=tuple(
            _motif_interface_from_dict(_expect_object(item, "motif interface"))
            for item in _expect_array(
                _required(data, "interfaces", "semantic motif"),
                "semantic_motif.interfaces",
            )
        ),
        bindings=tuple(
            _role_binding_from_dict(_expect_object(item, "role binding"))
            for item in _expect_array(
                _required(data, "bindings", "semantic motif"),
                "semantic_motif.bindings",
            )
        ),
        confidence=_expect_float(
            _required(data, "confidence", "semantic motif"),
            "semantic_motif.confidence",
        ),
        evidence=tuple(
            _semantic_evidence_from_dict(_expect_object(item, "semantic evidence"))
            for item in _expect_array(
                _required(data, "evidence", "semantic motif"),
                "semantic_motif.evidence",
            )
        ),
    )


def _motif_interface_to_dict(interface: MotifInterface) -> JSONObject:
    """Serialize one motif interface."""

    return {
        "kind": "motif_interface",
        "role": interface.role,
        "net": _net_ref_to_dict(interface.net),
        "direction": interface.direction.value,
    }


def _motif_interface_from_dict(data: JSONObject) -> MotifInterface:
    """Deserialize one motif interface."""

    _require_kind(data, "motif_interface", "motif interface")
    return MotifInterface(
        role=_expect_str(
            _required(data, "role", "motif interface"), "motif_interface.role"
        ),
        net=_net_ref_from_value(_required(data, "net", "motif interface")),
        direction=InterfaceDirection(
            _expect_str(
                _required(data, "direction", "motif interface"),
                "motif_interface.direction",
            )
        ),
    )


def _role_binding_to_dict(binding: RoleBinding) -> JSONObject:
    """Serialize one motif role binding."""

    subjects: list[JSONValue] = [
        _semantic_subject_to_dict(subject) for subject in binding.subjects
    ]
    return {
        "kind": "role_binding",
        "role": binding.role,
        "subjects": subjects,
    }


def _role_binding_from_dict(data: JSONObject) -> RoleBinding:
    """Deserialize one motif role binding."""

    _require_kind(data, "role_binding", "role binding")
    return RoleBinding(
        role=_expect_str(_required(data, "role", "role binding"), "role_binding.role"),
        subjects=tuple(
            _semantic_subject_from_value(item)
            for item in _expect_array(
                _required(data, "subjects", "role binding"),
                "role_binding.subjects",
            )
        ),
    )


def _semantic_evidence_to_dict(evidence: SemanticEvidence) -> JSONObject:
    """Serialize recognizer evidence."""

    subjects: list[JSONValue] = [
        _semantic_subject_to_dict(subject) for subject in evidence.subjects
    ]
    return {
        "kind": "semantic_evidence",
        "recognizer": evidence.recognizer,
        "rule": evidence.rule,
        "subjects": subjects,
        "detail": evidence.detail,
    }


def _semantic_evidence_from_dict(data: JSONObject) -> SemanticEvidence:
    """Deserialize recognizer evidence."""

    _require_kind(data, "semantic_evidence", "semantic evidence")
    return SemanticEvidence(
        recognizer=_expect_str(
            _required(data, "recognizer", "semantic evidence"),
            "semantic_evidence.recognizer",
        ),
        rule=_expect_str(
            _required(data, "rule", "semantic evidence"), "semantic_evidence.rule"
        ),
        subjects=tuple(
            _semantic_subject_from_value(item)
            for item in _expect_array(
                _required(data, "subjects", "semantic evidence"),
                "semantic_evidence.subjects",
            )
        ),
        detail=_expect_str(
            _required(data, "detail", "semantic evidence"),
            "semantic_evidence.detail",
        ),
    )


def _relation_to_dict(relation: SemanticRelation) -> JSONObject:
    """Serialize one tagged semantic-relation union member."""

    if isinstance(relation, FlowPath):
        subjects: list[JSONValue] = [
            _semantic_subject_to_dict(subject) for subject in relation.subjects
        ]
        nets: list[JSONValue] = [_net_ref_to_dict(net) for net in relation.nets]
        return {
            "kind": "flow_path",
            "path_id": relation.path_id,
            "subjects": subjects,
            "nets": nets,
            "importance": relation.importance,
        }
    if isinstance(relation, FeedbackRelation):
        return {
            "kind": "feedback_relation",
            "source": _semantic_subject_to_dict(relation.source),
            "target": _semantic_subject_to_dict(relation.target),
            "net": _net_ref_to_dict(relation.net),
        }
    if isinstance(relation, SymmetryRelation):
        pairs: list[JSONValue] = [
            {
                "left": _semantic_subject_to_dict(left),
                "right": _semantic_subject_to_dict(right),
            }
            for left, right in relation.pairs
        ]
        return {"kind": "symmetry_relation", "pairs": pairs}
    if isinstance(relation, RepetitionRelation):
        repeated: list[JSONValue] = [
            _semantic_subject_to_dict(subject) for subject in relation.subjects
        ]
        return {"kind": "repetition_relation", "subjects": repeated}
    targets: list[JSONValue] = [
        _semantic_subject_to_dict(subject) for subject in relation.targets
    ]
    return {
        "kind": "control_relation",
        "control": _net_ref_to_dict(relation.control),
        "targets": targets,
    }


def _relation_from_dict(data: JSONObject) -> SemanticRelation:
    """Deserialize one tagged semantic-relation union member."""

    kind = _expect_str(_required(data, "kind", "semantic relation"), "relation.kind")
    if kind == "flow_path":
        return FlowPath(
            path_id=_expect_str(
                _required(data, "path_id", "flow path"), "flow_path.path_id"
            ),
            subjects=tuple(
                _semantic_subject_from_value(item)
                for item in _expect_array(
                    _required(data, "subjects", "flow path"), "flow_path.subjects"
                )
            ),
            nets=tuple(
                _net_ref_from_value(item)
                for item in _expect_array(
                    _required(data, "nets", "flow path"), "flow_path.nets"
                )
            ),
            importance=_expect_int(
                _required(data, "importance", "flow path"), "flow_path.importance"
            ),
        )
    if kind == "feedback_relation":
        return FeedbackRelation(
            source=_semantic_subject_from_value(
                _required(data, "source", "feedback relation")
            ),
            target=_semantic_subject_from_value(
                _required(data, "target", "feedback relation")
            ),
            net=_net_ref_from_value(_required(data, "net", "feedback relation")),
        )
    if kind == "symmetry_relation":
        return SymmetryRelation(
            pairs=tuple(
                (
                    _semantic_subject_from_value(
                        _required(pair, "left", "symmetry pair")
                    ),
                    _semantic_subject_from_value(
                        _required(pair, "right", "symmetry pair")
                    ),
                )
                for item in _expect_array(
                    _required(data, "pairs", "symmetry relation"),
                    "symmetry_relation.pairs",
                )
                for pair in (_expect_object(item, "symmetry pair"),)
            )
        )
    if kind == "repetition_relation":
        return RepetitionRelation(
            subjects=tuple(
                _semantic_subject_from_value(item)
                for item in _expect_array(
                    _required(data, "subjects", "repetition relation"),
                    "repetition_relation.subjects",
                )
            )
        )
    if kind == "control_relation":
        return ControlRelation(
            control=_net_ref_from_value(_required(data, "control", "control relation")),
            targets=tuple(
                _semantic_subject_from_value(item)
                for item in _expect_array(
                    _required(data, "targets", "control relation"),
                    "control_relation.targets",
                )
            ),
        )
    raise ValueError(f"unknown semantic relation kind {kind!r}")


def _net_semantics_to_dict(item: NetSemantics) -> JSONObject:
    """Serialize human-facing net semantics."""

    roles: list[JSONValue] = [role.value for role in item.roles]
    return {
        "kind": "net_semantics",
        "net": _net_ref_to_dict(item.net),
        "roles": roles,
        "importance": item.importance,
        "confidence": item.confidence,
    }


def _net_semantics_from_dict(data: JSONObject) -> NetSemantics:
    """Deserialize human-facing net semantics."""

    _require_kind(data, "net_semantics", "net semantics")
    return NetSemantics(
        net=_net_ref_from_value(_required(data, "net", "net semantics")),
        roles=tuple(
            SignalRole(_expect_str(item, "net_semantics.roles item"))
            for item in _expect_array(
                _required(data, "roles", "net semantics"), "net_semantics.roles"
            )
        ),
        importance=_expect_int(
            _required(data, "importance", "net semantics"),
            "net_semantics.importance",
        ),
        confidence=_expect_float(
            _required(data, "confidence", "net semantics"),
            "net_semantics.confidence",
        ),
    )


def _program_node_to_dict(node: ProgramNode) -> JSONObject:
    """Serialize one tagged visual-program node union member."""

    if isinstance(node, AtomNode):
        owned_devices: list[JSONValue] = [
            _primitive_ref_to_dict(device) for device in node.owned_devices
        ]
        return {
            "kind": "atom_node",
            "node_id": node.node_id,
            "subject": _atom_subject_to_dict(node.subject),
            "owned_devices": owned_devices,
            "variant": node.variant,
        }
    if isinstance(node, ComposeNode):
        children: list[JSONValue] = [
            _program_node_ref_to_dict(child) for child in node.children
        ]
        return {
            "kind": "compose_node",
            "node_id": node.node_id,
            "operator": node.operator.value,
            "children": children,
        }
    if isinstance(node, MirrorNode):
        return {
            "kind": "mirror_node",
            "node_id": node.node_id,
            "left": _program_node_ref_to_dict(node.left),
            "right": _program_node_ref_to_dict(node.right),
            "axis": node.axis.value,
        }
    if isinstance(node, FeedbackNode):
        return {
            "kind": "feedback_node",
            "node_id": node.node_id,
            "body": _program_node_ref_to_dict(node.body),
            "net": _net_ref_to_dict(node.net),
            "corridor": node.corridor.value,
        }
    instances: list[JSONValue] = [
        _program_node_ref_to_dict(instance) for instance in node.instances
    ]
    return {
        "kind": "repeat_node",
        "node_id": node.node_id,
        "instances": instances,
        "axis": node.axis.value,
    }


def _program_node_from_dict(data: JSONObject) -> ProgramNode:
    """Deserialize one tagged visual-program node union member."""

    kind = _expect_str(_required(data, "kind", "program node"), "program_node.kind")
    node_id = _expect_str(
        _required(data, "node_id", "program node"), "program_node.node_id"
    )
    if kind == "atom_node":
        subject = _semantic_subject_from_value(_required(data, "subject", "atom node"))
        if not isinstance(subject, (PrimitiveRef, MotifRef)):
            raise ValueError("atom_node.subject must be primitive_ref or motif_ref")
        return AtomNode(
            node_id=node_id,
            subject=subject,
            owned_devices=tuple(
                _primitive_ref_from_value(item)
                for item in _expect_array(
                    _required(data, "owned_devices", "atom node"),
                    "atom_node.owned_devices",
                )
            ),
            variant=_expect_str(
                _required(data, "variant", "atom node"), "atom_node.variant"
            ),
        )
    if kind == "compose_node":
        return ComposeNode(
            node_id=node_id,
            operator=CompositionOp(
                _expect_str(
                    _required(data, "operator", "compose node"),
                    "compose_node.operator",
                )
            ),
            children=tuple(
                _program_node_ref_from_value(item)
                for item in _expect_array(
                    _required(data, "children", "compose node"),
                    "compose_node.children",
                )
            ),
        )
    if kind == "mirror_node":
        return MirrorNode(
            node_id=node_id,
            left=_program_node_ref_from_value(_required(data, "left", "mirror node")),
            right=_program_node_ref_from_value(_required(data, "right", "mirror node")),
            axis=Axis(
                _expect_str(_required(data, "axis", "mirror node"), "mirror_node.axis")
            ),
        )
    if kind == "feedback_node":
        return FeedbackNode(
            node_id=node_id,
            body=_program_node_ref_from_value(_required(data, "body", "feedback node")),
            net=_net_ref_from_value(_required(data, "net", "feedback node")),
            corridor=Corridor(
                _expect_str(
                    _required(data, "corridor", "feedback node"),
                    "feedback_node.corridor",
                )
            ),
        )
    if kind == "repeat_node":
        return RepeatNode(
            node_id=node_id,
            instances=tuple(
                _program_node_ref_from_value(item)
                for item in _expect_array(
                    _required(data, "instances", "repeat node"),
                    "repeat_node.instances",
                )
            ),
            axis=Axis(
                _expect_str(_required(data, "axis", "repeat node"), "repeat_node.axis")
            ),
        )
    raise ValueError(f"unknown program node kind {kind!r}")


def _connection_intent_to_dict(intent: ConnectionIntent) -> JSONObject:
    """Serialize one connection presentation intent."""

    terminals: list[JSONValue] = [
        _terminal_ref_to_dict(terminal) for terminal in intent.terminals
    ]
    return {
        "kind": "connection_intent",
        "net": _net_ref_to_dict(intent.net),
        "terminals": terminals,
        "encoding": intent.encoding.value,
        "corridor": intent.corridor.value,
        "importance": intent.importance,
    }


def _connection_intent_from_dict(data: JSONObject) -> ConnectionIntent:
    """Deserialize one connection presentation intent."""

    _require_kind(data, "connection_intent", "connection intent")
    return ConnectionIntent(
        net=_net_ref_from_value(_required(data, "net", "connection intent")),
        terminals=tuple(
            _terminal_ref_from_value(item)
            for item in _expect_array(
                _required(data, "terminals", "connection intent"),
                "connection_intent.terminals",
            )
        ),
        encoding=ConnectionEncoding(
            _expect_str(
                _required(data, "encoding", "connection intent"),
                "connection_intent.encoding",
            )
        ),
        corridor=Corridor(
            _expect_str(
                _required(data, "corridor", "connection intent"),
                "connection_intent.corridor",
            )
        ),
        importance=_expect_int(
            _required(data, "importance", "connection intent"),
            "connection_intent.importance",
        ),
    )


def _placement_to_dict(placement: DevicePlacement) -> JSONObject:
    """Serialize one realized device placement."""

    return {
        "kind": "device_placement",
        "device": _primitive_ref_to_dict(PrimitiveRef(placement.device)),
        "center": _point_to_dict(placement.center),
        "orientation": placement.orientation.value,
    }


def _placement_from_dict(data: JSONObject) -> DevicePlacement:
    """Deserialize one realized device placement."""

    _require_kind(data, "device_placement", "device placement")
    return DevicePlacement(
        device=_primitive_ref_from_value(
            _required(data, "device", "device placement")
        ).name,
        center=_point_from_value(_required(data, "center", "device placement")),
        orientation=Orientation(
            _expect_str(
                _required(data, "orientation", "device placement"),
                "device_placement.orientation",
            )
        ),
    )


def _port_to_dict(port: PortPlacement) -> JSONObject:
    """Serialize one realized port placement."""

    return {
        "kind": "port_placement",
        "port": _port_ref_to_dict(PortRef(NetRef(port.net))),
        "point": _point_to_dict(port.point),
        "side": port.side.value,
    }


def _port_from_dict(data: JSONObject) -> PortPlacement:
    """Deserialize one realized port placement."""

    _require_kind(data, "port_placement", "port placement")
    return PortPlacement(
        net=_port_ref_from_value(_required(data, "port", "port placement")).net.name,
        point=_point_from_value(_required(data, "point", "port placement")),
        side=PortSide(
            _expect_str(
                _required(data, "side", "port placement"), "port_placement.side"
            )
        ),
    )


def _route_to_dict(route: NetRoute) -> JSONObject:
    """Serialize one realized route including checked labels and hidden terminals."""

    paths: list[JSONValue] = [
        {
            "kind": "wire_path",
            "points": [_point_to_dict(point) for point in path.points],
        }
        for path in route.paths
    ]
    junctions: list[JSONValue] = [_point_to_dict(point) for point in route.junctions]
    labels: list[JSONValue] = [_net_label_to_dict(label) for label in route.labels]
    unrouted: list[JSONValue] = list(route.unrouted_terminals)
    hidden: list[JSONValue] = list(route.hidden_terminals)
    return {
        "kind": "net_route",
        "net": _net_ref_to_dict(NetRef(route.net)),
        "paths": paths,
        "junctions": junctions,
        "unrouted_terminals": unrouted,
        "labels": labels,
        "hidden_terminals": hidden,
    }


def _route_from_dict(data: JSONObject) -> NetRoute:
    """Deserialize one realized route."""

    _require_kind(data, "net_route", "net route")
    return NetRoute(
        net=_net_ref_from_value(_required(data, "net", "net route")).name,
        paths=tuple(
            _wire_path_from_dict(_expect_object(item, "wire path"))
            for item in _expect_array(
                _required(data, "paths", "net route"), "net_route.paths"
            )
        ),
        junctions=tuple(
            _point_from_value(item)
            for item in _expect_array(
                _required(data, "junctions", "net route"),
                "net_route.junctions",
            )
        ),
        unrouted_terminals=tuple(
            _expect_str(item, "net_route.unrouted_terminals item")
            for item in _expect_array(
                _required(data, "unrouted_terminals", "net route"),
                "net_route.unrouted_terminals",
            )
        ),
        labels=tuple(
            _net_label_from_dict(_expect_object(item, "net label"))
            for item in _expect_array(
                _required(data, "labels", "net route"), "net_route.labels"
            )
        ),
        hidden_terminals=tuple(
            _expect_str(item, "net_route.hidden_terminals item")
            for item in _expect_array(
                _required(data, "hidden_terminals", "net route"),
                "net_route.hidden_terminals",
            )
        ),
    )


def _wire_path_from_dict(data: JSONObject) -> WirePath:
    """Deserialize one orthogonal route path."""

    _require_kind(data, "wire_path", "wire path")
    return WirePath(
        points=tuple(
            _point_from_value(item)
            for item in _expect_array(
                _required(data, "points", "wire path"), "wire_path.points"
            )
        )
    )


def _net_label_to_dict(label: NetLabel) -> JSONObject:
    """Serialize one directional same-net label."""

    return {
        "kind": "net_label",
        "point": _point_to_dict(label.point),
        "text": label.text,
        "side": label.side.value,
        "display_text": label.display_text,
    }


def _net_label_from_dict(data: JSONObject) -> NetLabel:
    """Deserialize one directional same-net label."""

    _require_kind(data, "net_label", "net label")
    return NetLabel(
        point=_point_from_value(_required(data, "point", "net label")),
        text=_expect_str(_required(data, "text", "net label"), "net_label.text"),
        side=PortSide(
            _expect_str(_required(data, "side", "net label"), "net_label.side")
        ),
        display_text=_expect_optional_str(
            _required(data, "display_text", "net label"),
            "net_label.display_text",
        ),
    )


def _node_bounds_to_dict(item: ProgramNodeBounds) -> JSONObject:
    """Serialize realized bounds for one program node."""

    return {
        "kind": "program_node_bounds",
        "node": _program_node_ref_to_dict(item.node),
        "bounds": _bounds_to_dict(item.bounds),
    }


def _node_bounds_from_dict(data: JSONObject) -> ProgramNodeBounds:
    """Deserialize realized bounds for one program node."""

    _require_kind(data, "program_node_bounds", "program node bounds")
    return ProgramNodeBounds(
        node=_program_node_ref_from_value(
            _required(data, "node", "program node bounds")
        ),
        bounds=_bounds_from_value(_required(data, "bounds", "program node bounds")),
    )


def _tier_to_dict(tier: TierEvaluation) -> JSONObject:
    """Serialize one lexicographic evaluation tier."""

    findings: list[JSONValue] = [_finding_to_dict(finding) for finding in tier.findings]
    return {
        "kind": "tier_evaluation",
        "tier": tier.tier.value,
        "cost": tier.cost,
        "findings": findings,
    }


def _tier_from_dict(data: JSONObject) -> TierEvaluation:
    """Deserialize one lexicographic evaluation tier."""

    _require_kind(data, "tier_evaluation", "tier evaluation")
    return TierEvaluation(
        tier=EvaluationTier(
            _expect_str(
                _required(data, "tier", "tier evaluation"), "tier_evaluation.tier"
            )
        ),
        cost=_expect_float(
            _required(data, "cost", "tier evaluation"), "tier_evaluation.cost"
        ),
        findings=tuple(
            _finding_from_dict(_expect_object(item, "evaluation finding"))
            for item in _expect_array(
                _required(data, "findings", "tier evaluation"),
                "tier_evaluation.findings",
            )
        ),
    )


def _finding_to_dict(finding: EvaluationFinding) -> JSONObject:
    """Serialize one analytic evaluation finding."""

    subjects: list[JSONValue] = [
        _evaluation_subject_to_dict(subject) for subject in finding.subjects
    ]
    evidence: list[JSONValue] = list(finding.evidence)
    return {
        "kind": "evaluation_finding",
        "code": finding.code,
        "tier": finding.tier.value,
        "required": finding.required,
        "value": finding.value,
        "subjects": subjects,
        "evidence": evidence,
    }


def _finding_from_dict(data: JSONObject) -> EvaluationFinding:
    """Deserialize one analytic evaluation finding."""

    _require_kind(data, "evaluation_finding", "evaluation finding")
    return EvaluationFinding(
        code=_expect_str(
            _required(data, "code", "evaluation finding"),
            "evaluation_finding.code",
        ),
        tier=EvaluationTier(
            _expect_str(
                _required(data, "tier", "evaluation finding"),
                "evaluation_finding.tier",
            )
        ),
        required=_expect_bool(
            _required(data, "required", "evaluation finding"),
            "evaluation_finding.required",
        ),
        value=_expect_float(
            _required(data, "value", "evaluation finding"),
            "evaluation_finding.value",
        ),
        subjects=tuple(
            _evaluation_subject_from_value(item)
            for item in _expect_array(
                _required(data, "subjects", "evaluation finding"),
                "evaluation_finding.subjects",
            )
        ),
        evidence=tuple(
            _expect_str(item, "evaluation_finding.evidence item")
            for item in _expect_array(
                _required(data, "evidence", "evaluation finding"),
                "evaluation_finding.evidence",
            )
        ),
    )


def _semantic_subject_to_dict(subject: SemanticSubjectRef) -> JSONObject:
    """Serialize one tagged semantic-subject reference."""

    if isinstance(subject, PrimitiveRef):
        return _primitive_ref_to_dict(subject)
    if isinstance(subject, NetRef):
        return _net_ref_to_dict(subject)
    if isinstance(subject, PortRef):
        return _port_ref_to_dict(subject)
    return _motif_ref_to_dict(subject)


def _semantic_subject_from_value(value: JSONValue) -> SemanticSubjectRef:
    """Deserialize one tagged semantic-subject reference."""

    data = _expect_object(value, "semantic subject reference")
    kind = _expect_str(
        _required(data, "kind", "semantic subject reference"),
        "semantic_subject.kind",
    )
    if kind == "primitive_ref":
        return _primitive_ref_from_dict(data)
    if kind == "net_ref":
        return _net_ref_from_dict(data)
    if kind == "port_ref":
        return _port_ref_from_dict(data)
    if kind == "motif_ref":
        return _motif_ref_from_dict(data)
    raise ValueError(f"unknown semantic subject reference kind {kind!r}")


def _atom_subject_to_dict(subject: MotifRef | PrimitiveRef) -> JSONObject:
    """Serialize one atom subject reference."""

    if isinstance(subject, PrimitiveRef):
        return _primitive_ref_to_dict(subject)
    return _motif_ref_to_dict(subject)


def _terminal_ref_to_dict(terminal: TerminalRef) -> JSONObject:
    """Serialize one tagged device-terminal or cell-port reference."""

    if isinstance(terminal, PortRef):
        return _port_ref_to_dict(terminal)
    return {
        "kind": "device_terminal_ref",
        "device": _primitive_ref_to_dict(terminal.device),
        "terminal": terminal.terminal,
    }


def _terminal_ref_from_value(value: JSONValue) -> TerminalRef:
    """Deserialize one tagged device-terminal or cell-port reference."""

    data = _expect_object(value, "terminal reference")
    kind = _expect_str(
        _required(data, "kind", "terminal reference"), "terminal_reference.kind"
    )
    if kind == "port_ref":
        return _port_ref_from_dict(data)
    if kind == "device_terminal_ref":
        return DeviceTerminalRef(
            device=_primitive_ref_from_value(
                _required(data, "device", "device terminal reference")
            ),
            terminal=_expect_str(
                _required(data, "terminal", "device terminal reference"),
                "device_terminal_ref.terminal",
            ),
        )
    raise ValueError(f"unknown terminal reference kind {kind!r}")


def _evaluation_subject_to_dict(subject: EvaluationSubjectRef) -> JSONObject:
    """Serialize one tagged evaluation-subject reference."""

    if isinstance(subject, ProgramNodeRef):
        return _program_node_ref_to_dict(subject)
    if isinstance(subject, DeviceTerminalRef):
        return _terminal_ref_to_dict(subject)
    return _semantic_subject_to_dict(subject)


def _evaluation_subject_from_value(value: JSONValue) -> EvaluationSubjectRef:
    """Deserialize one tagged evaluation-subject reference."""

    data = _expect_object(value, "evaluation subject reference")
    kind = _expect_str(
        _required(data, "kind", "evaluation subject reference"),
        "evaluation_subject.kind",
    )
    if kind == "program_node_ref":
        return _program_node_ref_from_dict(data)
    if kind == "device_terminal_ref":
        return _terminal_ref_from_value(data)
    return _semantic_subject_from_value(data)


def _primitive_ref_to_dict(ref: PrimitiveRef) -> JSONObject:
    """Serialize a primitive reference."""

    return {"kind": "primitive_ref", "name": ref.name}


def _primitive_ref_from_value(value: JSONValue) -> PrimitiveRef:
    """Deserialize a primitive reference from a JSON value."""

    return _primitive_ref_from_dict(_expect_object(value, "primitive reference"))


def _primitive_ref_from_dict(data: JSONObject) -> PrimitiveRef:
    """Deserialize a primitive reference from a JSON object."""

    _require_kind(data, "primitive_ref", "primitive reference")
    return PrimitiveRef(
        _expect_str(
            _required(data, "name", "primitive reference"), "primitive_ref.name"
        )
    )


def _net_ref_to_dict(ref: NetRef) -> JSONObject:
    """Serialize a net reference."""

    return {"kind": "net_ref", "name": ref.name}


def _net_ref_from_value(value: JSONValue) -> NetRef:
    """Deserialize a net reference from a JSON value."""

    return _net_ref_from_dict(_expect_object(value, "net reference"))


def _net_ref_from_dict(data: JSONObject) -> NetRef:
    """Deserialize a net reference from a JSON object."""

    _require_kind(data, "net_ref", "net reference")
    return NetRef(_expect_str(_required(data, "name", "net reference"), "net_ref.name"))


def _port_ref_to_dict(ref: PortRef) -> JSONObject:
    """Serialize a cell-port reference."""

    return {"kind": "port_ref", "net": _net_ref_to_dict(ref.net)}


def _port_ref_from_value(value: JSONValue) -> PortRef:
    """Deserialize a cell-port reference from a JSON value."""

    return _port_ref_from_dict(_expect_object(value, "port reference"))


def _port_ref_from_dict(data: JSONObject) -> PortRef:
    """Deserialize a cell-port reference from a JSON object."""

    _require_kind(data, "port_ref", "port reference")
    return PortRef(_net_ref_from_value(_required(data, "net", "port reference")))


def _motif_ref_to_dict(ref: MotifRef) -> JSONObject:
    """Serialize a motif reference."""

    return {"kind": "motif_ref", "motif_id": ref.motif_id}


def _motif_ref_from_value(value: JSONValue) -> MotifRef:
    """Deserialize a motif reference from a JSON value."""

    return _motif_ref_from_dict(_expect_object(value, "motif reference"))


def _motif_ref_from_dict(data: JSONObject) -> MotifRef:
    """Deserialize a motif reference from a JSON object."""

    _require_kind(data, "motif_ref", "motif reference")
    return MotifRef(
        _expect_str(
            _required(data, "motif_id", "motif reference"), "motif_ref.motif_id"
        )
    )


def _program_node_ref_to_dict(ref: ProgramNodeRef) -> JSONObject:
    """Serialize a visual-program node reference."""

    return {"kind": "program_node_ref", "node_id": ref.node_id}


def _program_node_ref_from_value(value: JSONValue) -> ProgramNodeRef:
    """Deserialize a visual-program node reference from a JSON value."""

    return _program_node_ref_from_dict(_expect_object(value, "program node reference"))


def _program_node_ref_from_dict(data: JSONObject) -> ProgramNodeRef:
    """Deserialize a visual-program node reference from a JSON object."""

    _require_kind(data, "program_node_ref", "program node reference")
    return ProgramNodeRef(
        _expect_str(
            _required(data, "node_id", "program node reference"),
            "program_node_ref.node_id",
        )
    )


def _point_to_dict(point: GridPoint) -> JSONObject:
    """Serialize one logical grid point."""

    return {"kind": "grid_point", "x": point.x, "y": point.y}


def _point_from_value(value: JSONValue) -> GridPoint:
    """Deserialize one logical grid point."""

    data = _expect_object(value, "grid point")
    _require_kind(data, "grid_point", "grid point")
    return GridPoint(
        x=_expect_int(_required(data, "x", "grid point"), "grid_point.x"),
        y=_expect_int(_required(data, "y", "grid point"), "grid_point.y"),
    )


def _bounds_to_dict(bounds: GridBounds) -> JSONObject:
    """Serialize one logical grid bounding box."""

    return {
        "kind": "grid_bounds",
        "min_x": bounds.min_x,
        "min_y": bounds.min_y,
        "max_x": bounds.max_x,
        "max_y": bounds.max_y,
    }


def _bounds_from_value(value: JSONValue) -> GridBounds:
    """Deserialize one logical grid bounding box."""

    data = _expect_object(value, "grid bounds")
    _require_kind(data, "grid_bounds", "grid bounds")
    return GridBounds(
        min_x=_expect_int(_required(data, "min_x", "grid bounds"), "grid_bounds.min_x"),
        min_y=_expect_int(_required(data, "min_y", "grid bounds"), "grid_bounds.min_y"),
        max_x=_expect_int(_required(data, "max_x", "grid bounds"), "grid_bounds.max_x"),
        max_y=_expect_int(_required(data, "max_y", "grid bounds"), "grid_bounds.max_y"),
    )


def _required(data: JSONObject, key: str, label: str) -> JSONValue:
    """Return a required object member without conflating absence and null."""

    if key not in data:
        raise ValueError(f"{label} is missing required field {key!r}")
    return data[key]


def _require_kind(data: JSONObject, expected: str, label: str) -> None:
    """Require the stable union or artifact discriminator ``expected``."""

    actual = _expect_str(_required(data, "kind", label), f"{label}.kind")
    if actual != expected:
        raise ValueError(f"{label}.kind must be {expected!r}, got {actual!r}")


def _expect_object(value: JSONValue, label: str) -> JSONObject:
    """Return ``value`` as a JSON object or raise ``ValueError``."""

    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _expect_array(value: JSONValue, label: str) -> list[JSONValue]:
    """Return ``value`` as a JSON array or raise ``ValueError``."""

    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    return value


def _expect_str(value: JSONValue, label: str) -> str:
    """Return ``value`` as a string or raise ``ValueError``."""

    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _expect_optional_str(value: JSONValue, label: str) -> str | None:
    """Return ``value`` as a nullable string or raise ``ValueError``."""

    if value is None:
        return None
    return _expect_str(value, label)


def _expect_bool(value: JSONValue, label: str) -> bool:
    """Return ``value`` as a boolean or raise ``ValueError``."""

    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _expect_int(value: JSONValue, label: str) -> int:
    """Return ``value`` as a non-boolean integer or raise ``ValueError``."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    return value


def _expect_float(value: JSONValue, label: str) -> float:
    """Return ``value`` as a non-boolean JSON number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    return float(value)

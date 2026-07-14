"""Partition-free analytic evaluation for semantic visual programs.

The legacy drawing evaluator deliberately validates the historical
partition/place/route contract.  This module instead evaluates a complete
``RealizedDiagram`` against its source semantics and coordinate-free visual
program.  Candidate ordering is lexicographic: no amount of compactness can
compensate for an electrical or semantic violation.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.costs import evaluate_scene_tidy
from beauty_sch.drawing.ir import (
    DrawingStage,
    GridBounds,
    GridPoint,
    NetRoute,
    SchematicState,
    WirePath,
    expand_path,
    route_pin_points,
    terminal_point,
)
from beauty_sch.drawing.presentation import presentation_conflicts
from beauty_sch.visual.contracts import (
    DiagramEvaluation,
    EvaluationFinding,
    EvaluationTier,
    TierEvaluation,
    VisualContext,
)
from beauty_sch.visual.program import (
    ComposeNode,
    CompositionOp,
    ConnectionEncoding,
    Corridor,
    FeedbackNode,
    MirrorNode,
    ProgramNodeBounds,
    ProgramNodeRef,
    RealizedDiagram,
    VisualProgram,
    validate_visual_program,
)
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    DeviceTerminalRef,
    FlowPath,
    InterfaceDirection,
    MotifRef,
    NetRef,
    PortRef,
    PrimitiveRef,
    SemanticSubjectRef,
)


def realized_diagram_state(diagram: RealizedDiagram) -> SchematicState:
    """Adapt a realized scene for the existing renderer and scene validator.

    No synthetic ``Partition`` is introduced.  The returned drawing stage is
    only a geometry/rendering compatibility view; it is not fed through the
    legacy four-stage pipeline.
    """

    return SchematicState(
        problem=diagram.problem,
        stage=DrawingStage.TIDY,
        algorithm=diagram.algorithm,
        placements=diagram.placements,
        ports=diagram.ports,
        routes=diagram.routes,
        annotations=(
            ("visual_program_id", diagram.program_id),
            ("visual_realization_id", diagram.realization_id),
        ),
    )


class AnalyticDiagramEvaluator:
    """Evaluate electrical, semantic, and presentation tiers analytically."""

    name = "analytic-lexicographic"

    def evaluate(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        candidate: RealizedDiagram,
        context: VisualContext,
    ) -> DiagramEvaluation:
        """Return a deterministic lexicographic report for ``candidate``."""

        state = realized_diagram_state(candidate)
        scene_report = evaluate_scene_tidy(state, context.rules)
        electrical_findings = tuple(
            EvaluationFinding(
                code="electrical.scene",
                tier=EvaluationTier.ELECTRICAL,
                required=True,
                value=1.0,
                evidence=(violation,),
            )
            for violation in scene_report.hard_violations
        )

        semantic_findings = list(_program_validation_findings(program, semantic))
        semantic_findings.extend(_composition_findings(program, candidate.node_bounds))
        semantic_findings.extend(_connection_intent_findings(program, state))
        semantic_findings.extend(
            _feedback_corridor_findings(program, candidate.node_bounds, state)
        )
        semantic_findings.extend(_flow_findings(semantic, candidate))

        crossings = _crossing_count(state.routes)
        conflicts = presentation_conflicts(state)
        ambiguity_findings: list[EvaluationFinding] = []
        if crossings:
            ambiguity_findings.append(
                EvaluationFinding(
                    code="ambiguity.crossings",
                    tier=EvaluationTier.AMBIGUITY,
                    required=False,
                    value=float(crossings),
                    evidence=(f"different-net crossing points={crossings}",),
                )
            )
        if conflicts.total:
            ambiguity_findings.append(
                EvaluationFinding(
                    code="ambiguity.presentation_conflicts",
                    tier=EvaluationTier.AMBIGUITY,
                    required=False,
                    value=float(conflicts.total),
                    evidence=(conflicts.evidence,),
                )
            )
        inverter_interface_findings = _inverter_interface_findings(
            semantic,
            candidate,
        )
        ambiguity_findings.extend(inverter_interface_findings)

        flow_nets = {
            net.name
            for relation in semantic.relations
            if isinstance(relation, FlowPath)
            for net in relation.nets
        }
        main_bends = sum(
            _route_bends(route) for route in state.routes if route.net in flow_nets
        )
        backtracks = sum(
            finding.code == "semantic.flow_backtrack" for finding in semantic_findings
        )
        main_flow_findings: list[EvaluationFinding] = []
        if backtracks:
            main_flow_findings.append(
                EvaluationFinding(
                    code="main_flow.backtracks",
                    tier=EvaluationTier.MAIN_FLOW,
                    required=False,
                    value=float(backtracks),
                    evidence=(f"backtracking subject pairs={backtracks}",),
                )
            )
        if main_bends:
            main_flow_findings.append(
                EvaluationFinding(
                    code="main_flow.bends",
                    tier=EvaluationTier.MAIN_FLOW,
                    required=False,
                    value=float(main_bends),
                    evidence=(f"main-flow bends={main_bends}",),
                )
            )

        mirror_error = _mirror_error(program, candidate.node_bounds)
        all_bends = sum(_route_bends(route) for route in state.routes)
        nonmain_bends = max(0, all_bends - main_bends)
        label_count = sum(len(route.labels) for route in state.routes)
        visual_findings = tuple(
            finding
            for finding in (
                EvaluationFinding(
                    code="visual.mirror_error",
                    tier=EvaluationTier.VISUAL,
                    required=False,
                    value=mirror_error,
                    evidence=(f"mirror dimension error={mirror_error:g}",),
                )
                if mirror_error
                else None,
                EvaluationFinding(
                    code="visual.nonmain_bends",
                    tier=EvaluationTier.VISUAL,
                    required=False,
                    value=float(nonmain_bends),
                    evidence=(f"non-main bends={nonmain_bends}",),
                )
                if nonmain_bends
                else None,
                EvaluationFinding(
                    code="visual.labels",
                    tier=EvaluationTier.VISUAL,
                    required=False,
                    value=float(label_count),
                    evidence=(f"labels={label_count}",),
                )
                if label_count
                else None,
            )
            if finding is not None
        )

        bounds = state.presentation_bounds
        area = float(bounds.width * bounds.height) if bounds is not None else 0.0
        port_lead = _max_signal_port_lead(state)
        compactness_findings = tuple(
            finding
            for finding in (
                EvaluationFinding(
                    code="compactness.area",
                    tier=EvaluationTier.COMPACTNESS,
                    required=False,
                    value=area,
                    evidence=(f"presentation area={area:g}",),
                )
                if area
                else None,
                EvaluationFinding(
                    code="compactness.port_lead",
                    tier=EvaluationTier.COMPACTNESS,
                    required=False,
                    value=float(port_lead),
                    evidence=(f"maximum signal port lead={port_lead}",),
                )
                if port_lead
                else None,
            )
            if finding is not None
        )

        return DiagramEvaluation(
            realization_id=candidate.realization_id,
            tiers=(
                TierEvaluation(
                    EvaluationTier.ELECTRICAL,
                    float(len(electrical_findings)),
                    electrical_findings,
                ),
                TierEvaluation(
                    EvaluationTier.SEMANTIC,
                    float(len(semantic_findings)),
                    tuple(semantic_findings),
                ),
                TierEvaluation(
                    EvaluationTier.AMBIGUITY,
                    crossings * 10.0
                    + conflicts.total
                    + 25.0 * len(inverter_interface_findings),
                    tuple(ambiguity_findings),
                ),
                TierEvaluation(
                    EvaluationTier.MAIN_FLOW,
                    backtracks * 100.0 + main_bends,
                    tuple(main_flow_findings),
                ),
                TierEvaluation(
                    EvaluationTier.VISUAL,
                    mirror_error * 10.0 + nonmain_bends + label_count * 0.25,
                    visual_findings,
                ),
                TierEvaluation(
                    EvaluationTier.COMPACTNESS,
                    area / 1000.0 + port_lead,
                    compactness_findings,
                ),
            ),
        )


def _program_validation_findings(
    program: VisualProgram,
    semantic: CircuitVisualIR,
) -> tuple[EvaluationFinding, ...]:
    return tuple(
        EvaluationFinding(
            code=f"semantic.program.{issue.code}",
            tier=EvaluationTier.SEMANTIC,
            required=True,
            value=1.0,
            evidence=(issue.path, issue.message),
        )
        for issue in validate_visual_program(program, semantic)
    )


def _composition_findings(
    program: VisualProgram,
    node_bounds: tuple[ProgramNodeBounds, ...],
) -> tuple[EvaluationFinding, ...]:
    bounds = {item.node.node_id: item.bounds for item in node_bounds}
    findings: list[EvaluationFinding] = []
    for node in program.nodes:
        if not isinstance(node, ComposeNode):
            continue
        children = [bounds.get(child.node_id) for child in node.children]
        if any(item is None for item in children):
            findings.append(
                EvaluationFinding(
                    code="semantic.missing_node_bounds",
                    tier=EvaluationTier.SEMANTIC,
                    required=True,
                    value=1.0,
                    subjects=(ProgramNodeRef(node.node_id),),
                )
            )
            continue
        resolved = [item for item in children if item is not None]
        for left, right in zip(resolved, resolved[1:], strict=False):
            violated = (
                node.operator == CompositionOp.HCHAIN
                and left.max_x >= right.min_x
                or node.operator == CompositionOp.VSTACK
                and left.max_y >= right.min_y
            )
            if violated:
                findings.append(
                    EvaluationFinding(
                        code="semantic.composition_order",
                        tier=EvaluationTier.SEMANTIC,
                        required=True,
                        value=1.0,
                        subjects=(ProgramNodeRef(node.node_id),),
                        evidence=(node.operator.value,),
                    )
                )
    return tuple(findings)


def _connection_intent_findings(
    program: VisualProgram,
    state: SchematicState,
) -> tuple[EvaluationFinding, ...]:
    route_by_net = {route.net: route for route in state.routes}
    labelled_nets = {
        intent.net.name
        for intent in program.connections
        if intent.encoding == ConnectionEncoding.LOCAL_LABEL
    }
    findings: list[EvaluationFinding] = []
    for intent in program.connections:
        route = route_by_net.get(intent.net.name)
        if route is None:
            findings.append(
                _semantic_finding(
                    "semantic.missing_route",
                    intent.net,
                    f"net={intent.net.name}",
                )
            )
            continue
        terminal_points = dict(route_pin_points(state, intent.net.name))
        target_keys = (
            tuple(_terminal_key(item) for item in intent.terminals)
            if intent.terminals
            else tuple(terminal_points)
        )
        visible_keys = tuple(
            key for key in target_keys if key not in route.hidden_terminals
        )
        if intent.encoding == ConnectionEncoding.HIDDEN:
            missing = sorted(set(target_keys) - set(route.hidden_terminals))
            if missing:
                findings.append(
                    _semantic_finding(
                        "semantic.hidden_intent_mismatch",
                        intent.net,
                        "visible terminals=" + ",".join(missing),
                    )
                )
            continue
        if intent.encoding == ConnectionEncoding.LOCAL_LABEL:
            if not _labels_cover_terminals(route, terminal_points, visible_keys):
                findings.append(
                    _semantic_finding(
                        "semantic.label_intent_mismatch",
                        intent.net,
                        f"net={intent.net.name}",
                    )
                )
            continue
        if intent.encoding == ConnectionEncoding.LOCAL_SUPPLY:
            continue
        graph = _route_graph(route)
        points = [
            terminal_points[key] for key in visible_keys if key in terminal_points
        ]
        if len(points) >= 2 and not _points_connected(graph, points):
            findings.append(
                _semantic_finding(
                    "semantic.physical_intent_mismatch",
                    intent.net,
                    f"encoding={intent.encoding.value}",
                )
            )
        if (
            route.labels
            and intent.encoding
            in {
                ConnectionEncoding.WIRE,
                ConnectionEncoding.BACKBONE,
                ConnectionEncoding.BUS,
            }
            and intent.net.name not in labelled_nets
        ):
            findings.append(
                _semantic_finding(
                    "semantic.unexpected_virtual_connection",
                    intent.net,
                    f"labels={len(route.labels)}",
                )
            )
    return tuple(findings)


def _feedback_corridor_findings(
    program: VisualProgram,
    node_bounds: tuple[ProgramNodeBounds, ...],
    state: SchematicState,
) -> tuple[EvaluationFinding, ...]:
    bounds = {item.node.node_id: item.bounds for item in node_bounds}
    routes = {route.net: route for route in state.routes}
    findings: list[EvaluationFinding] = []
    for node in program.nodes:
        if not isinstance(node, FeedbackNode) or node.corridor == Corridor.INLINE:
            continue
        body_bounds = bounds.get(node.body.node_id)
        route = routes.get(node.net.name)
        if body_bounds is None or route is None:
            findings.append(
                _semantic_finding(
                    "semantic.feedback_unrealized",
                    node.net,
                    f"feedback node={node.node_id}",
                )
            )
            continue
        horizontal_edges = [
            edge
            for path in route.paths
            for edge in expand_path(path)
            if edge[0].y == edge[1].y
        ]
        top = node.corridor in {Corridor.ABOVE, Corridor.OUTSIDE_TOP}
        margin = (
            2
            if node.corridor
            in {
                Corridor.OUTSIDE_TOP,
                Corridor.OUTSIDE_BOTTOM,
            }
            else 1
        )
        legal = any(
            (top and left.y <= body_bounds.min_y - margin)
            or (not top and left.y >= body_bounds.max_y + margin)
            for left, _right in horizontal_edges
        )
        if not legal:
            findings.append(
                _semantic_finding(
                    "semantic.feedback_corridor",
                    node.net,
                    f"required corridor={node.corridor.value}",
                )
            )
    return tuple(findings)


def _flow_findings(
    semantic: CircuitVisualIR,
    candidate: RealizedDiagram,
) -> tuple[EvaluationFinding, ...]:
    findings: list[EvaluationFinding] = []
    for relation in semantic.relations:
        if not isinstance(relation, FlowPath):
            continue
        centers = [
            _subject_center(semantic, candidate, subject)
            for subject in relation.subjects
        ]
        for left, right in zip(centers, centers[1:], strict=False):
            if left is not None and right is not None and left.x >= right.x:
                findings.append(
                    EvaluationFinding(
                        code="semantic.flow_backtrack",
                        tier=EvaluationTier.SEMANTIC,
                        required=True,
                        value=1.0,
                        evidence=(relation.path_id, f"x={left.x}->{right.x}"),
                    )
                )
    return tuple(findings)


def _subject_center(
    semantic: CircuitVisualIR,
    candidate: RealizedDiagram,
    subject: SemanticSubjectRef,
) -> GridPoint | None:
    if isinstance(subject, PrimitiveRef):
        try:
            return candidate.placement(subject.name).center
        except KeyError:
            return None
    if isinstance(subject, MotifRef):
        try:
            motif = semantic.motif(subject.motif_id)
        except KeyError:
            return None
        points = [
            candidate.placement(device.name).center
            for device in motif.devices
            if any(
                placement.device == device.name for placement in candidate.placements
            )
        ]
        return _point_center(points)
    if isinstance(subject, PortRef):
        try:
            return candidate.port(subject.net.name).point
        except KeyError:
            return None
    if isinstance(subject, NetRef):
        try:
            return candidate.port(subject.name).point
        except KeyError:
            return None


def _point_center(points: list[GridPoint]) -> GridPoint | None:
    if not points:
        return None
    return GridPoint(
        round(sum(point.x for point in points) / len(points)),
        round(sum(point.y for point in points) / len(points)),
    )


def _semantic_finding(
    code: str,
    net: NetRef,
    evidence: str,
) -> EvaluationFinding:
    return EvaluationFinding(
        code=code,
        tier=EvaluationTier.SEMANTIC,
        required=True,
        value=1.0,
        subjects=(net,),
        evidence=(evidence,),
    )


def _terminal_key(terminal: DeviceTerminalRef | PortRef) -> str:
    if isinstance(terminal, DeviceTerminalRef):
        return f"{terminal.device.name}.{terminal.terminal}"
    return f"port:{terminal.net.name}"


def _route_graph(route: NetRoute) -> nx.Graph[GridPoint]:
    graph: nx.Graph[GridPoint] = nx.Graph()
    for path in route.paths:
        graph.add_edges_from(expand_path(path))
    return graph


def _points_connected(graph: nx.Graph[GridPoint], points: list[GridPoint]) -> bool:
    if not points:
        return True
    root = points[0]
    return root in graph and all(
        point == root or point in graph and nx.has_path(graph, root, point)
        for point in points[1:]
    )


def _labels_cover_terminals(
    route: NetRoute,
    terminal_points: dict[str, GridPoint],
    terminal_keys: tuple[str, ...],
) -> bool:
    label_points = {label.point for label in route.labels if label.text == route.net}
    if len(label_points) < 2:
        return False
    graph = _route_graph(route)
    for key in terminal_keys:
        point = terminal_points.get(key)
        if point is None:
            return False
        if point in label_points:
            continue
        if point not in graph or not any(
            label in graph and nx.has_path(graph, point, label)
            for label in label_points
        ):
            return False
    return True


def _inverter_interface_findings(
    semantic: CircuitVisualIR,
    candidate: RealizedDiagram,
) -> tuple[EvaluationFinding, ...]:
    """Report inverter inputs that do not expose one centered local anchor.

    CDL has two gate terminals, while the publication glyph has one input.
    A legal glyph therefore contains the complete common-gate bar and either
    docks every physical branch at its midpoint or places one local label at
    that midpoint.  Crossings by other nets do not count as attachments.
    """

    routes = {route.net: route for route in candidate.routes}
    findings: list[EvaluationFinding] = []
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
        route = routes.get(net)
        if route is None:
            continue
        gate_points = tuple(
            terminal_point(
                semantic.source.primitive(device.name),
                candidate.placement(device.name),
                "g",
            )
            for device in motif.devices
            if semantic.source.primitive(device.name).kind
            in {DeviceKind.NMOS, DeviceKind.PMOS}
            and semantic.source.primitive(device.name).net_for("g") == net
        )
        if len(gate_points) != 2:
            continue
        first, second = gate_points
        if first.x == second.x:
            center = GridPoint(first.x, round((first.y + second.y) / 2))
        elif first.y == second.y:
            center = GridPoint(round((first.x + second.x) / 2), first.y)
        else:
            findings.append(
                EvaluationFinding(
                    code="ambiguity.inverter_input_interface",
                    tier=EvaluationTier.AMBIGUITY,
                    required=False,
                    value=1.0,
                    subjects=(MotifRef(motif.motif_id), NetRef(net)),
                    evidence=("complementary gate anchors are not aligned",),
                )
            )
            continue

        bus_edges = set(expand_path(WirePath((first, second))))
        route_edges = {edge for path in route.paths for edge in expand_path(path)}
        bus_points = {point for edge in bus_edges for point in edge}
        attachments = tuple(
            point
            for edge in route_edges - bus_edges
            if sum(endpoint in bus_points for endpoint in edge) == 1
            for point in edge
            if point in bus_points
        )
        centered_label = any(
            label.text == net and label.point == center for label in route.labels
        )
        centered = (
            bus_edges <= route_edges
            and all(point == center for point in attachments)
            and (bool(attachments) or centered_label)
        )
        if centered:
            continue
        findings.append(
            EvaluationFinding(
                code="ambiguity.inverter_input_interface",
                tier=EvaluationTier.AMBIGUITY,
                required=False,
                value=1.0,
                subjects=(MotifRef(motif.motif_id), NetRef(net)),
                evidence=(
                    f"net={net}; center={center}; attachments={attachments}; "
                    f"center_label={centered_label}",
                ),
            )
        )
    return tuple(findings)


def _crossing_count(routes: tuple[NetRoute, ...]) -> int:
    owners: dict[GridPoint, set[str]] = defaultdict(set)
    for route in routes:
        for path in route.paths:
            for left, right in expand_path(path):
                owners[left].add(route.net)
                owners[right].add(route.net)
    return sum(len(nets) > 1 for nets in owners.values())


def _route_bends(route: NetRoute) -> int:
    bends = 0
    for path in route.paths:
        for before, point, after in zip(
            path.points,
            path.points[1:],
            path.points[2:],
            strict=False,
        ):
            if not (before.x == point.x == after.x or before.y == point.y == after.y):
                bends += 1
    return bends


def _mirror_error(
    program: VisualProgram,
    node_bounds: tuple[ProgramNodeBounds, ...],
) -> float:
    bounds = {item.node.node_id: item.bounds for item in node_bounds}
    error = 0.0
    for node in program.nodes:
        if not isinstance(node, MirrorNode):
            continue
        left = bounds.get(node.left.node_id)
        right = bounds.get(node.right.node_id)
        if left is None or right is None:
            error += 10.0
            continue
        error += abs(left.width - right.width) + abs(left.height - right.height)
    return error


def _max_signal_port_lead(state: SchematicState) -> int:
    maximum = 0
    for port in state.ports:
        if state.problem.net(port.net).role != NetRole.SIGNAL:
            continue
        anchors = [
            point
            for terminal, point in route_pin_points(state, port.net)
            if not terminal.startswith("port:")
        ]
        if anchors:
            maximum = max(
                maximum,
                min(port.point.manhattan_distance(point) for point in anchors),
            )
    return maximum


def diagram_bounds(diagram: RealizedDiagram) -> GridBounds | None:
    """Return the presentation bounds of a realized diagram."""

    return realized_diagram_state(diagram).presentation_bounds

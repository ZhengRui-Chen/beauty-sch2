"""Regressions for the partition-free semantic visual compiler."""

from __future__ import annotations

import json
from pathlib import Path

from beauty_sch.drawing.ir import GridPoint, WirePath, expand_path, route_pin_points
from beauty_sch.drawing.problem import build_drawing_problem
from beauty_sch.visual import (
    AnalyticDiagramEvaluator,
    EvaluationTier,
    FeedbackNode,
    FeedbackRelation,
    FlowPath,
    GrammarJointSynthesizer,
    GrammarVisualPlanner,
    SemanticPipelineConfig,
    StructuralSemanticRecognizer,
    VisualContext,
    VisualEvent,
    VisualStage,
    artifact_from_dict,
    artifact_to_dict,
    realized_diagram_state,
    synthesize_problem,
    validate_semantic_ir,
    validate_visual_program,
    write_semantic_pipeline_artifacts,
)
from tests.test_drawing_pipeline import _subckt


def test_recognizer_recovers_balanced_mux_narrative() -> None:
    problem = build_drawing_problem(_subckt("pipeline_tg_mux_tree4_x1.cdl"))

    semantic = StructuralSemanticRecognizer().recognize(problem, VisualContext())[0]

    assert validate_semantic_ir(semantic) == ()
    muxes = [
        motif
        for motif in semantic.motifs
        if motif.kind == "logic.transmission_gate_mux_tree"
    ]
    assert len(muxes) == 1
    assert (
        len(
            [
                relation
                for relation in semantic.relations
                if isinstance(relation, FlowPath)
            ]
        )
        == 4
    )
    assert {role.role for role in muxes[0].bindings} >= {
        "data_leaves",
        "select_controls",
        "transmission_stages",
        "tree_root",
    }


def test_visual_program_is_coordinate_free_and_exact_owning() -> None:
    problem = build_drawing_problem(_subckt("pipeline_tg_mux_tree4_x1.cdl"))
    semantic = StructuralSemanticRecognizer().recognize(problem, VisualContext())[0]

    programs = GrammarVisualPlanner().plan(semantic, VisualContext())

    assert len(programs) == 2
    for program in programs:
        assert validate_visual_program(program, semantic) == ()
        assert not hasattr(program, "partitions")
        assert not hasattr(program, "placements")
        assert not hasattr(program, "routes")
        assert artifact_from_dict(artifact_to_dict(program)) == program


def test_dff_feedback_is_explicit_and_semantically_valid() -> None:
    problem = build_drawing_problem(_subckt("generic_cells__dffq_x1.cdl"))
    semantic = StructuralSemanticRecognizer().recognize(problem, VisualContext())[0]
    programs = GrammarVisualPlanner().plan(semantic, VisualContext())

    assert (
        sum(motif.kind == "memory.local_state_loop" for motif in semantic.motifs) == 2
    )
    assert any(
        isinstance(relation, FeedbackRelation) for relation in semantic.relations
    )
    assert all(
        any(isinstance(node, FeedbackNode) for node in program.nodes)
        for program in programs
    )

    result = synthesize_problem(
        problem,
        config=SemanticPipelineConfig(repair_rounds=0),
    )
    electrical = result.evaluation.tier(EvaluationTier.ELECTRICAL)
    semantic_tier = result.evaluation.tier(EvaluationTier.SEMANTIC)
    assert electrical is not None and electrical.required_violation_count == 0
    assert semantic_tier is not None and semantic_tier.required_violation_count == 0


def test_pipeline_emits_every_new_stage_and_selects_lexicographically() -> None:
    problem = build_drawing_problem(_subckt("pipeline_tg_mux_tree4_x1.cdl"))
    events: list[VisualEvent] = []

    def observe(event: VisualEvent) -> None:
        events.append(event)

    result = synthesize_problem(
        problem,
        config=SemanticPipelineConfig(repair_rounds=1),
        observers=(observe,),
    )

    assert result.failures == ()
    assert result.selected == min(
        result.candidates,
        key=lambda candidate: (
            candidate.evaluation.selection_key,
            candidate.repair_round,
            candidate.diagram.realization_id,
        ),
    )
    assert not hasattr(result.final_diagram, "partitions")
    assert {event.stage for event in events} >= {
        VisualStage.SEMANTIC,
        VisualStage.PLAN,
        VisualStage.REALIZE,
        VisualStage.REPAIR,
        VisualStage.VERIFY,
    }


def test_visual_plugins_are_directly_replaceable() -> None:
    problem = build_drawing_problem(_subckt("pipeline_inv_x1.cdl"))
    semantic = StructuralSemanticRecognizer().recognize(problem, VisualContext())[0]
    program = GrammarVisualPlanner().plan(semantic, VisualContext())[0]
    diagram = GrammarJointSynthesizer(routing_orders=("fanout",)).synthesize(
        semantic,
        program,
        VisualContext(),
    )[0]

    evaluation = AnalyticDiagramEvaluator().evaluate(
        semantic,
        program,
        diagram,
        VisualContext(),
    )

    assert evaluation.selection_key[:2] == (0, 0)


def test_inverter_inputs_use_one_centered_visual_interface() -> None:
    """Physical and labelled INV inputs both dock at the common-gate midpoint."""

    problem = build_drawing_problem(_subckt("pipeline_tg_mux_tree4_x1.cdl"))
    result = synthesize_problem(
        problem,
        config=SemanticPipelineConfig(repair_rounds=0),
    )
    diagram = result.final_diagram
    semantic = result.selected.semantic
    routes = {route.net: route for route in diagram.routes}
    state = realized_diagram_state(diagram)

    for motif in semantic.motifs:
        if motif.kind != "logic.inverter":
            continue
        net = next(
            interface.net.name
            for interface in motif.interfaces
            if interface.direction.value == "input"
        )
        gate_keys = {f"{device.name}.g" for device in motif.devices}
        gates = tuple(
            point
            for terminal, point in route_pin_points(state, net)
            if terminal in gate_keys
        )
        assert len(gates) == 2
        assert gates[0].x == gates[1].x
        center = GridPoint(gates[0].x, round((gates[0].y + gates[1].y) / 2))
        route = routes[net]
        route_edges = {edge for path in route.paths for edge in expand_path(path)}
        bus_edges = set(expand_path(WirePath((gates[0], gates[1]))))
        assert bus_edges <= route_edges
        assert not any(label.point in set(gates) for label in route.labels)

        bus_points = {point for edge in bus_edges for point in edge}
        attachment_points = {
            point
            for edge in route_edges - bus_edges
            if sum(endpoint in bus_points for endpoint in edge) == 1
            for point in edge
            if point in bus_points
        }
        centered_label = any(label.point == center for label in route.labels)
        assert attachment_points == {center} or (
            not attachment_points and centered_label
        )

    ambiguity = result.evaluation.tier(EvaluationTier.AMBIGUITY)
    assert ambiguity is not None
    assert not any(
        finding.code == "ambiguity.inverter_input_interface"
        for finding in ambiguity.findings
    )


def test_artifact_writer_preserves_intermediate_states(
    tmp_path: Path,
) -> None:
    problem = build_drawing_problem(_subckt("pipeline_inv_x1.cdl"))
    result = synthesize_problem(
        problem,
        config=SemanticPipelineConfig(repair_rounds=0),
    )

    paths = write_semantic_pipeline_artifacts(result, tmp_path / "visual")

    assert paths.final_svg.exists()
    assert paths.summary_json.exists()
    summary = json.loads(paths.summary_json.read_text(encoding="utf-8"))
    assert summary["selected"]["selection_key"][:2] == [0, 0]
    events = json.loads((paths.output_dir / "events.json").read_text(encoding="utf-8"))
    assert {event["stage"] for event in events} >= {
        "semantic",
        "plan",
        "realize",
        "verify",
    }
    assert any(path.suffix == ".svg" for path in paths.snapshot_files)

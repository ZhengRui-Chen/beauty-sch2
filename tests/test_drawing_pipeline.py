from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import pytest

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    PinRole,
    Subckt,
    parse_cdl_file,
    parse_cdl_text,
)
from beauty_sch.drawing import (
    DebugSkin,
    DrawingStage,
    FlatPartitioner,
    GridPoint,
    OrthogonalTidier,
    PipelineConfig,
    PortSide,
    SchematicState,
    StageContext,
    StageEvent,
    StructuralPartitioner,
    SvgRenderer,
    WirePath,
    analyze_structure,
    build_initial_state,
    built_in_registry,
    decompose_cmos_block,
    draw_subckt,
    evaluate_placement,
    evaluate_quality,
    layout_diffusion_topology,
    load_state,
    optimize_pipelines,
    state_digest,
    state_from_dict,
    state_to_dict,
    terminal_point,
    write_pipeline_artifacts,
)
from beauty_sch.drawing.skins import svg_id
from beauty_sch.errors import BeautySchConfigError

FIXTURE_ROOT = Path("tests/fixtures/cdl/valid")
QUALITY_EXPECTATIONS = Path("tests/fixtures/drawing/quality/expectations.json")


class _CustomPartitioner:
    @property
    def name(self) -> str:
        return "custom-flat"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = FlatPartitioner().partition(state, context)
        return replace(result, algorithm=self.name)


def _mapping() -> CdlDeviceMapping:
    return CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            ),
            "D": LineFormat(prefix="D", pin_roles=(PinRole.A, PinRole.C)),
        },
        model_patterns=[
            ModelPatternDef(
                pattern=r"^nfet$", kind=DeviceKind.NMOS, allowed_prefixes=("M",)
            ),
            ModelPatternDef(
                pattern=r"^pfet$", kind=DeviceKind.PMOS, allowed_prefixes=("M",)
            ),
            ModelPatternDef(
                pattern=r"^dio$", kind=DeviceKind.DIODE, allowed_prefixes=("D",)
            ),
        ],
        options=MappingOptions(case_insensitive_model=True),
    )


def _subckt(fixture_name: str) -> Subckt:
    netlist = parse_cdl_file(FIXTURE_ROOT / fixture_name, mapping=_mapping())
    return next(iter(netlist.subckts.values()))


def test_quality_confidence_reports_topology_coverage_not_constant_certainty() -> None:
    inverter = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    flip_flop = draw_subckt(_subckt("generic_cells__dffq_x1.cdl"))

    assert inverter.quality.confidence >= 0.9
    assert flip_flop.quality.confidence < inverter.quality.confidence


def test_structural_analysis_preserves_devices_and_finds_transmission_gate() -> None:
    state = build_initial_state(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    analysis = analyze_structure(state)

    assert analysis.coverage > 0.5
    assert any(block.kind == "transmission_gate" for block in analysis.blocks)
    members = {member for block in analysis.blocks for member in block.members}
    assert members == {primitive.name for primitive in state.problem.primitives}
    assert all(block.name for block in analysis.blocks)


def test_cmos_diffusion_decomposition_exposes_series_and_parallel_geometry() -> None:
    state = build_initial_state(_subckt("pipeline_nand2_x1.cdl"))
    members = tuple(primitive.name for primitive in state.problem.primitives)

    pair = decompose_cmos_block(state.problem, members)

    assert pair is not None
    assert pair.pull_up.width == 2
    assert pair.pull_up.height == 1
    assert pair.pull_down.width == 1
    assert pair.pull_down.height == 2
    assert {
        slot.device for slot in layout_diffusion_topology(pair.pull_up.topology)
    } == {
        primitive.name
        for primitive in state.problem.primitives
        if primitive.kind == DeviceKind.PMOS
    }
    assert {slot.y for slot in layout_diffusion_topology(pair.pull_down.topology)} == {
        0,
        1,
    }


def test_structural_partitioner_is_a_replaceable_stage_with_annotations() -> None:
    state = build_initial_state(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    result = StructuralPartitioner().partition(state, StageContext())

    assert result.algorithm == "structural"
    annotations = dict(result.annotations)
    assert annotations["partition_style"] == "structural-blocks"
    assert annotations["structure_summary"]
    assert {
        member for partition in result.partitions for member in partition.members
    } == {primitive.name for primitive in state.problem.primitives}


def test_problem_keeps_original_models_params_and_diode() -> None:
    netlist = parse_cdl_text(
        """
        .SUBCKT CELL A Y VDD VSS
        M0 Y A VSS VSS nfet W=0.31u L=0.10u
        D0 Y VSS dio AREA=2
        .ENDS CELL
        """,
        mapping=_mapping(),
    )
    state = build_initial_state(netlist.subckts["CELL"])

    mos = state.problem.primitive("M0")
    diode = state.problem.primitive("D0")
    assert mos.model == "nfet"
    assert dict(mos.params) == {"L": "0.10u", "W": "0.31u"}
    assert diode.kind == DeviceKind.DIODE
    assert diode.net_for("a") == "Y"


def test_pipeline_emits_stable_stage_snapshots() -> None:
    subckt = _subckt("pipeline_inv_x1.cdl")
    events: list[StageEvent] = []

    def observe(event: StageEvent) -> None:
        events.append(event)

    result = draw_subckt(subckt, observers=(observe,))

    assert [snapshot.stage for snapshot in result.snapshots] == [
        DrawingStage.INPUT,
        DrawingStage.PARTITION,
        DrawingStage.PLACE,
        DrawingStage.ROUTE,
        DrawingStage.TIDY,
    ]
    assert result.quality.electrical_status == "PASS"
    assert result.quality.score > 0
    assert events
    assert result.snapshots[0].state.placements == ()
    assert result.snapshots[2].state.routes == ()


def test_pipeline_uses_explicit_algorithm_selection() -> None:
    subckt = _subckt("pipeline_nand2_x1.cdl")
    result = draw_subckt(
        subckt,
        config=PipelineConfig(
            partitioners=("flat",),
            placers=("cmos-row",),
            routers=("astar",),
            tidiers=("noop",),
            seed=17,
        ),
    )

    assert [snapshot.algorithm for snapshot in result.snapshots[1:]] == [
        "flat",
        "cmos-row",
        "astar",
        "noop",
    ]
    assert result.quality.electrical_status == "PASS"


def test_unknown_algorithm_error_lists_available_plugins() -> None:
    subckt = _subckt("pipeline_inv_x1.cdl")
    with pytest.raises(BeautySchConfigError, match="available"):
        draw_subckt(
            subckt,
            config=PipelineConfig(partitioners=("not-a-partitioner",)),
        )


def test_external_stage_plugin_can_be_registered_without_pipeline_changes() -> None:
    registry = built_in_registry()
    registry.register_partitioner(_CustomPartitioner())

    result = draw_subckt(
        _subckt("pipeline_inv_x1.cdl"),
        config=PipelineConfig(partitioners=("custom-flat",)),
        registry=registry,
    )

    assert result.snapshots[1].algorithm == "custom-flat"
    assert result.quality.electrical_status == "PASS"


@pytest.mark.parametrize(
    "fixture_name",
    [
        "pipeline_inv_x1.cdl",
        "pipeline_nand2_x1.cdl",
        "pipeline_nor2_x1.cdl",
        "pipeline_tg_x1.cdl",
        "generic_cells__and2_x4.cdl",
    ],
)
def test_public_fixtures_are_electrically_complete(fixture_name: str) -> None:
    result = draw_subckt(_subckt(fixture_name))

    assert result.quality.electrical_status == "PASS"
    assert result.quality.hard_violations == ()
    assert len(result.final_state.placements) == len(
        result.final_state.problem.primitives
    )


def test_transmission_gate_endpoint_heuristic_orients_data_flow() -> None:
    tg_state = draw_subckt(_subckt("pipeline_tg_x1.cdl")).final_state
    dff_state = draw_subckt(_subckt("generic_cells__dffq_x1.cdl")).final_state

    assert tg_state.port("A").side == PortSide.LEFT
    assert tg_state.port("Y").side == PortSide.RIGHT
    assert dff_state.port("D").side == PortSide.LEFT
    assert dff_state.port("Q").side == PortSide.RIGHT


def test_quality_fixture_guards_baseline_aesthetics() -> None:
    raw: object = json.loads(QUALITY_EXPECTATIONS.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    for fixture_name, expectation_value in raw.items():
        assert isinstance(fixture_name, str)
        assert isinstance(expectation_value, dict)
        result = draw_subckt(_subckt(fixture_name))
        dimensions = dict(result.quality.dimensions)

        expected_status = expectation_value["electrical_status"]
        minimum_score = expectation_value["minimum_score"]
        minimum_routing = expectation_value["minimum_routing_score"]
        assert isinstance(expected_status, str)
        assert isinstance(minimum_score, (int, float))
        assert isinstance(minimum_routing, (int, float))
        assert result.quality.electrical_status == expected_status
        assert result.quality.score >= float(minimum_score)
        assert dimensions["routing"] >= float(minimum_routing)


def test_same_seed_is_byte_deterministic() -> None:
    subckt = _subckt("pipeline_nor2_x1.cdl")
    first = draw_subckt(subckt, config=PipelineConfig(seed=23))
    second = draw_subckt(subckt, config=PipelineConfig(seed=23))

    assert state_digest(first.final_state) == state_digest(second.final_state)
    assert SvgRenderer().render(first.final_state) == SvgRenderer().render(
        second.final_state
    )


def test_state_json_round_trip_is_lossless() -> None:
    final_state = draw_subckt(_subckt("pipeline_nand2_x1.cdl")).final_state

    restored = state_from_dict(state_to_dict(final_state))

    assert restored == final_state
    assert state_digest(restored) == state_digest(final_state)


def test_skin_swap_cannot_change_geometry_or_quality() -> None:
    final_state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    before = state_digest(final_state)

    ieee_svg = SvgRenderer().render(final_state)
    debug_svg = SvgRenderer(skin=DebugSkin()).render(final_state)

    assert 'data-skin="ieee"' in ieee_svg
    assert 'data-skin="debug"' in debug_svg
    assert "MP0" in debug_svg
    assert state_digest(final_state) == before
    assert evaluate_quality(final_state).electrical_status == "PASS"


def test_hard_violations_dominate_soft_aesthetic_cost() -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    final_state = result.final_state
    placements = list(final_state.placements)
    placements[1] = replace(placements[1], center=placements[0].center)
    broken = replace(final_state, placements=tuple(placements), routes=())

    placement_report = evaluate_placement(broken)
    quality = evaluate_quality(broken)

    assert any("overlap" in item for item in placement_report.hard_violations)
    assert quality.electrical_status == "FAIL"
    assert quality.score == 0


def test_route_through_foreign_terminal_is_a_hard_violation() -> None:
    final_state = draw_subckt(_subckt("pipeline_nand2_x1.cdl")).final_state
    primitive = final_state.problem.primitive("MPB")
    gate = terminal_point(primitive, final_state.placement("MPB"), "g")
    routes = list(final_state.routes)
    route_index = next(index for index, route in enumerate(routes) if route.net == "A")
    routes[route_index] = replace(
        routes[route_index],
        paths=routes[route_index].paths
        + (
            WirePath(
                points=(
                    GridPoint(gate.x, gate.y - 1),
                    GridPoint(gate.x, gate.y + 1),
                )
            ),
        ),
    )

    quality = evaluate_quality(replace(final_state, routes=tuple(routes)))

    assert quality.electrical_status == "FAIL"
    assert any("crosses terminal" in item for item in quality.hard_violations)


def test_floating_route_component_is_a_hard_violation() -> None:
    final_state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    routes = list(final_state.routes)
    route_index = next(index for index, route in enumerate(routes) if route.net == "A")
    routes[route_index] = replace(
        routes[route_index],
        paths=routes[route_index].paths
        + (
            WirePath(
                points=(GridPoint(-20, -20), GridPoint(-19, -20)),
            ),
        ),
    )

    quality = evaluate_quality(replace(final_state, routes=tuple(routes)))

    assert quality.electrical_status == "FAIL"
    assert any("floating route" in item for item in quality.hard_violations)


def test_tidy_is_idempotent() -> None:
    final_state = draw_subckt(_subckt("pipeline_nand2_x1.cdl")).final_state
    tidier = OrthogonalTidier()

    second = tidier.tidy(final_state, StageContext())
    third = tidier.tidy(second, StageContext())

    assert second == third


def test_pipeline_artifacts_include_each_state_and_quality(tmp_path: Path) -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))

    manifest = write_pipeline_artifacts(result, tmp_path / "run", skin=DebugSkin())

    names = {path.name for path in manifest.files}
    assert "00-input.json" in names
    assert "01-partition.svg" in names
    assert "02-place.svg" in names
    assert "03-route.json" in names
    assert "04-tidy.svg" in names
    assert "quality.json" in names
    assert "run.json" in names
    assert "final.svg" in names
    assert 'data-stage="tidy"' in (tmp_path / "run" / "final.svg").read_text()


def test_pipeline_artifact_snapshot_can_be_loaded_as_state(tmp_path: Path) -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    artifact_root = tmp_path / "run"
    write_pipeline_artifacts(result, artifact_root)

    restored = load_state(artifact_root / "02-place.json")

    assert restored == result.snapshots[2].state


def test_pipeline_artifact_snapshot_rejects_tampered_digest(tmp_path: Path) -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    artifact_root = tmp_path / "run"
    write_pipeline_artifacts(result, artifact_root)
    source = artifact_root / "03-route.json"
    payload: object = json.loads(source.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    payload["snapshot_id"] = "0" * 64
    tampered = artifact_root / "tampered.json"
    tampered.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="snapshot digest mismatch"):
        load_state(tampered)


def test_svg_ids_preserve_distinct_punctuation_names() -> None:
    final_state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    renamed = {"A": "A-B", "Y": "A_B"}
    problem = replace(
        final_state.problem,
        ports=tuple(renamed.get(net, net) for net in final_state.problem.ports),
        primitives=tuple(
            replace(
                primitive,
                pins=tuple(
                    replace(pin, net=renamed.get(pin.net, pin.net))
                    for pin in primitive.pins
                ),
            )
            for primitive in final_state.problem.primitives
        ),
        nets=tuple(
            replace(net, name=renamed.get(net.name, net.name))
            for net in final_state.problem.nets
        ),
    )
    renamed_state = replace(
        final_state,
        problem=problem,
        ports=tuple(
            replace(port, net=renamed.get(port.net, port.net))
            for port in final_state.ports
        ),
        routes=tuple(
            replace(route, net=renamed.get(route.net, route.net))
            for route in final_state.routes
        ),
    )

    root = ElementTree.fromstring(SvgRenderer().render(renamed_state))
    element_ids = [
        element.attrib["id"] for element in root.iter() if "id" in element.attrib
    ]

    assert svg_id("A-B") != svg_id("A_B")
    assert f"port-{svg_id('A-B')}" in element_ids
    assert f"port-{svg_id('A_B')}" in element_ids
    assert len(element_ids) == len(set(element_ids))


def test_complete_pipeline_portfolio_is_optimizable() -> None:
    initial = build_initial_state(_subckt("pipeline_nand2_x1.cdl"))
    optimized = optimize_pipelines(
        initial,
        (
            PipelineConfig(
                partitioners=("flat",),
                placers=("cmos-row",),
                routers=("manhattan",),
                tidiers=("noop",),
            ),
            PipelineConfig(seed=7),
        ),
    )

    assert len(optimized.candidates) == 2
    assert len(optimized.best.quality.hard_violations) == min(
        len(candidate.quality.hard_violations) for candidate in optimized.candidates
    )

"""Regression tests for drawing pipeline contracts and portfolio semantics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    NetRole,
    NetRoleRules,
    PinRole,
    Subckt,
    parse_cdl_file,
    parse_cdl_text,
)
from beauty_sch.drawing import (
    AStarRouter,
    CmosRowPlacer,
    CostComponent,
    DefaultAestheticCostModel,
    DrawingPipelineError,
    DrawingStage,
    FlatPartitioner,
    GridPoint,
    NoOpTidier,
    PipelineConfig,
    SchematicState,
    StageContext,
    built_in_registry,
    draw_subckt,
    score_placement,
    score_tidy,
)

FIXTURE_ROOT = Path("tests/fixtures/cdl/valid")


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


def _inverter() -> Subckt:
    netlist = parse_cdl_file(FIXTURE_ROOT / "pipeline_inv_x1.cdl", mapping=_mapping())
    return next(iter(netlist.subckts.values()))


def _single_lane_config(
    *,
    partitioners: tuple[str, ...] = ("flat",),
    placers: tuple[str, ...] = ("cmos-row",),
    routers: tuple[str, ...] = ("astar",),
    tidiers: tuple[str, ...] = ("noop",),
) -> PipelineConfig:
    return PipelineConfig(
        partitioners=partitioners,
        placers=placers,
        routers=routers,
        tidiers=tidiers,
    )


@dataclass(frozen=True, slots=True)
class _ProblemReplacingPartitioner:
    name: str = "bad-problem"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = FlatPartitioner().partition(state, context)
        changed_problem = replace(
            result.problem, cell_name=f"{result.problem.cell_name}_CORRUPTED"
        )
        return replace(result, algorithm=self.name, problem=changed_problem)


@dataclass(frozen=True, slots=True)
class _WrongLabelPartitioner:
    name: str = "wrong-label"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = FlatPartitioner().partition(state, context)
        return replace(result, algorithm="forged-label")


@dataclass(frozen=True, slots=True)
class _PlacementMutatingRouter:
    name: str = "bad-router"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = AStarRouter().route(state, context)
        first = result.placements[0]
        changed_first = replace(
            first, center=GridPoint(first.center.x + 20, first.center.y)
        )
        return replace(
            result,
            algorithm=self.name,
            placements=(changed_first, *result.placements[1:]),
        )


@dataclass(frozen=True, slots=True)
class _ExplodingRouter:
    name: str = "explode"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        del state, context
        raise RuntimeError("synthetic router failure")


@dataclass(frozen=True, slots=True)
class _TaggedPlacer:
    name: str
    lane: str

    def place(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = CmosRowPlacer().place(state, context)
        tagged = result.with_annotation("placement_lane", self.lane)
        return replace(tagged, algorithm=self.name)


@dataclass(frozen=True, slots=True)
class _ConditionalRouter:
    """Make the locally preferred placement electrically incomplete."""

    name: str = "conditional"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = AStarRouter().route(state, context)
        routes = (
            ()
            if dict(state.annotations)["placement_lane"] == "cheap"
            else result.routes
        )
        return replace(result, algorithm=self.name, routes=routes)


@dataclass(frozen=True, slots=True)
class _NamedNoOpTidier:
    name: str

    def tidy(self, state: SchematicState, context: StageContext) -> SchematicState:
        result = NoOpTidier().tidy(state, context)
        return replace(result, algorithm=self.name)


@dataclass(frozen=True, slots=True)
class _DroppingRoutesTidier:
    name: str = "broken-favorite"

    def tidy(self, state: SchematicState, context: StageContext) -> SchematicState:
        del context
        return replace(
            state,
            stage=DrawingStage.TIDY,
            algorithm=self.name,
            routes=(),
        )


@dataclass(frozen=True, slots=True)
class _PortfolioCostModel:
    """Prefer the cheap placement locally, independent of its routability."""

    default: DefaultAestheticCostModel = DefaultAestheticCostModel()

    def partition_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.partition_components(state)

    def placement_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        lane = dict(state.annotations).get("placement_lane")
        penalty = 0.0 if lane == "cheap" else 100.0
        return (CostComponent("local_preference", penalty, 1.0),)

    def routing_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.routing_components(state)

    def tidy_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.tidy_components(state)


@dataclass(frozen=True, slots=True)
class _TidierPreferenceCostModel:
    preferred: str
    default: DefaultAestheticCostModel = DefaultAestheticCostModel()

    def partition_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.partition_components(state)

    def placement_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.placement_components(state)

    def routing_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        return self.default.routing_components(state)

    def tidy_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        penalty = 0.0 if state.algorithm == self.preferred else 1_000_000.0
        return (CostComponent("tidier_preference", penalty, 1.0),)


def test_contract_violations_are_discarded_when_legal_siblings_exist() -> None:
    registry = built_in_registry()
    registry.register_partitioner(_ProblemReplacingPartitioner())
    registry.register_partitioner(_WrongLabelPartitioner())
    registry.register_router(_PlacementMutatingRouter())

    result = draw_subckt(
        _inverter(),
        registry=registry,
        config=_single_lane_config(
            partitioners=("bad-problem", "wrong-label", "flat"),
            routers=("bad-router", "astar"),
        ),
    )

    assert result.quality.electrical_status == "PASS"
    assert result.snapshots[1].algorithm == "flat"
    assert result.snapshots[3].algorithm == "astar"
    failures = "\n".join(result.candidate_failures)
    assert "changed the drawing problem" in failures
    assert "labeled its result 'forged-label'" in failures
    assert "changed placements" in failures


@pytest.mark.parametrize(
    ("config", "failure_text"),
    [
        (
            _single_lane_config(partitioners=("bad-problem",)),
            "changed the drawing problem",
        ),
        (
            _single_lane_config(partitioners=("wrong-label",)),
            "labeled its result 'forged-label'",
        ),
        (
            _single_lane_config(routers=("bad-router",)),
            "changed placements",
        ),
    ],
)
def test_all_contract_violations_raise_pipeline_error(
    config: PipelineConfig, failure_text: str
) -> None:
    registry = built_in_registry()
    registry.register_partitioner(_ProblemReplacingPartitioner())
    registry.register_partitioner(_WrongLabelPartitioner())
    registry.register_router(_PlacementMutatingRouter())

    with pytest.raises(
        DrawingPipelineError, match="all .* candidates failed"
    ) as caught:
        draw_subckt(_inverter(), registry=registry, config=config)

    assert failure_text in str(caught.value)


def test_plugin_exception_does_not_abort_other_portfolio_branches() -> None:
    registry = built_in_registry()
    registry.register_router(_ExplodingRouter())

    result = draw_subckt(
        _inverter(),
        registry=registry,
        config=_single_lane_config(routers=("explode", "astar")),
    )

    assert result.quality.electrical_status == "PASS"
    assert result.snapshots[3].algorithm == "astar"
    assert any(
        "route:explode: RuntimeError: synthetic router failure" in failure
        for failure in result.candidate_failures
    )


def test_final_quality_selection_is_not_greedy_at_placement_stage() -> None:
    registry = built_in_registry()
    cheap = _TaggedPlacer(name="locally-cheap", lane="cheap")
    routable = _TaggedPlacer(name="locally-expensive", lane="routable")
    router = _ConditionalRouter()
    registry.register_placer(cheap)
    registry.register_placer(routable)
    registry.register_router(router)
    model = _PortfolioCostModel()

    input_state = (
        draw_subckt(
            _inverter(), config=_single_lane_config(), registry=built_in_registry()
        )
        .snapshots[0]
        .state
    )
    partitioned = FlatPartitioner().partition(
        input_state, StageContext(cost_model=model)
    )
    cheap_state = cheap.place(partitioned, StageContext(cost_model=model))
    expensive_state = routable.place(partitioned, StageContext(cost_model=model))
    assert (
        score_placement(cheap_state, model).total
        < score_placement(expensive_state, model).total
    )

    result = draw_subckt(
        _inverter(),
        registry=registry,
        cost_model=model,
        config=_single_lane_config(
            placers=("locally-cheap", "locally-expensive"),
            routers=("conditional",),
        ),
    )

    assert result.quality.electrical_status == "PASS"
    assert result.snapshots[2].algorithm == "locally-expensive"


def test_custom_soft_cost_changes_selection_but_cannot_hide_hard_failure() -> None:
    registry = built_in_registry()
    registry.register_tidier(_NamedNoOpTidier(name="plain"))
    registry.register_tidier(_NamedNoOpTidier(name="favorite"))
    registry.register_tidier(_DroppingRoutesTidier())
    config = _single_lane_config(tidiers=("plain", "favorite"))

    default_result = draw_subckt(_inverter(), registry=registry, config=config)
    preferred_result = draw_subckt(
        _inverter(),
        registry=registry,
        config=config,
        cost_model=_TidierPreferenceCostModel(preferred="favorite"),
    )

    assert default_result.snapshots[4].algorithm == "plain"
    assert preferred_result.snapshots[4].algorithm == "favorite"

    legality_model = _TidierPreferenceCostModel(preferred="broken-favorite")
    legality_result = draw_subckt(
        _inverter(),
        registry=registry,
        config=_single_lane_config(tidiers=("broken-favorite", "plain")),
        cost_model=legality_model,
    )

    assert legality_result.quality.electrical_status == "PASS"
    assert legality_result.snapshots[4].algorithm == "plain"
    routed_state = legality_result.snapshots[3].state
    broken_state = _DroppingRoutesTidier().tidy(
        routed_state, StageContext(cost_model=legality_model)
    )
    assert score_tidy(broken_state, legality_model).hard_violations


def test_custom_net_role_rules_reach_draw_subckt_problem_builder() -> None:
    netlist = parse_cdl_text(
        """
        .SUBCKT CUSTOM_RAILS A Y SUP RET
        MP0 Y A SUP SUP pfet
        MN0 Y A RET RET nfet
        .ENDS CUSTOM_RAILS
        """,
        mapping=_mapping(),
    )
    subckt = netlist.subckts["CUSTOM_RAILS"]

    default_result = draw_subckt(subckt, config=_single_lane_config())
    custom_result = draw_subckt(
        subckt,
        config=_single_lane_config(),
        net_role_rules=NetRoleRules(power_nets=("SUP",), ground_nets=("RET",)),
    )

    assert default_result.final_state.problem.net("SUP").role == NetRole.SIGNAL
    assert default_result.final_state.problem.net("RET").role == NetRole.SIGNAL
    assert custom_result.final_state.problem.net("SUP").role == NetRole.POWER
    assert custom_result.final_state.problem.net("RET").role == NetRole.GROUND

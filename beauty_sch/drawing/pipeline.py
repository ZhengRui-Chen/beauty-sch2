"""Pipeline orchestration, plugin registry, snapshots, and portfolio search."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from beauty_sch.cdl import NetRoleRules, Subckt
from beauty_sch.drawing.algorithms import (
    AnnealingPlacer,
    AStarRouter,
    CmosRowPlacer,
    ConnectivityPartitioner,
    FlatPartitioner,
    ManhattanRouter,
    NegotiatedRouter,
    NoOpTidier,
    OrthogonalTidier,
    StructuralPartitioner,
    TopologyPlacer,
)
from beauty_sch.drawing.contracts import (
    Partitioner,
    Placer,
    Router,
    StageContext,
    StageObserver,
    Tidier,
)
from beauty_sch.drawing.costs import (
    AestheticCostModel,
    CostReport,
    DefaultAestheticCostModel,
    QualityReport,
    evaluate_quality_with_model,
    score_partition,
    score_placement,
    score_routing,
    score_tidy,
)
from beauty_sch.drawing.ir import DrawingStage, SchematicState
from beauty_sch.drawing.problem import build_initial_state
from beauty_sch.drawing.rules import IEEE_PUBLICATION_RULES, DrawingRuleSet
from beauty_sch.errors import BeautySchConfigError, BeautySchError


class DrawingPipelineError(BeautySchError):
    """Raised when no complete drawing candidate can be produced."""


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Names of plugins expanded as a complete cross-stage portfolio."""

    partitioners: tuple[str, ...] = ("connectivity", "structural")
    placers: tuple[str, ...] = ("topology", "annealing", "cmos-row")
    routers: tuple[str, ...] = ("negotiated", "manhattan")
    tidiers: tuple[str, ...] = ("orthogonal",)
    seed: int = 0


@dataclass(frozen=True, slots=True)
class PipelineSnapshot:
    """A selected immutable state and its freshly recomputed stage cost."""

    index: int
    stage: DrawingStage
    algorithm: str
    state: SchematicState
    cost: CostReport


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Selected checkpoints, final quality, and discarded plugin failures."""

    snapshots: tuple[PipelineSnapshot, ...]
    quality: QualityReport
    candidate_failures: tuple[str, ...] = ()

    @property
    def final_state(self) -> SchematicState:
        """Return the final selected state."""

        return self.snapshots[-1].state


@dataclass(slots=True)
class AlgorithmRegistry:
    """Explicit, replaceable mapping from CLI/config names to plugin objects."""

    partitioners: dict[str, Partitioner] = field(default_factory=dict)
    placers: dict[str, Placer] = field(default_factory=dict)
    routers: dict[str, Router] = field(default_factory=dict)
    tidiers: dict[str, Tidier] = field(default_factory=dict)

    def register_partitioner(self, algorithm: Partitioner) -> None:
        """Register or replace a partition plugin by name."""

        self.partitioners[algorithm.name] = algorithm

    def register_placer(self, algorithm: Placer) -> None:
        """Register or replace a placement plugin by name."""

        self.placers[algorithm.name] = algorithm

    def register_router(self, algorithm: Router) -> None:
        """Register or replace a routing plugin by name."""

        self.routers[algorithm.name] = algorithm

    def register_tidier(self, algorithm: Tidier) -> None:
        """Register or replace a tidy plugin by name."""

        self.tidiers[algorithm.name] = algorithm


def built_in_registry() -> AlgorithmRegistry:
    """Return a fresh registry containing all baseline algorithms."""

    registry = AlgorithmRegistry()
    registry.register_partitioner(FlatPartitioner())
    registry.register_partitioner(ConnectivityPartitioner())
    registry.register_partitioner(StructuralPartitioner())
    registry.register_placer(CmosRowPlacer())
    registry.register_placer(TopologyPlacer())
    registry.register_placer(AnnealingPlacer())
    registry.register_router(ManhattanRouter())
    registry.register_router(AStarRouter())
    registry.register_router(NegotiatedRouter())
    registry.register_tidier(NoOpTidier())
    registry.register_tidier(OrthogonalTidier())
    return registry


@dataclass(frozen=True, slots=True)
class SchematicPipeline:
    """A four-stage exhaustive portfolio with a replaceable soft objective."""

    partitioners: tuple[Partitioner, ...]
    placers: tuple[Placer, ...]
    routers: tuple[Router, ...]
    tidiers: tuple[Tidier, ...]
    seed: int = 0
    cost_model: AestheticCostModel = field(default_factory=DefaultAestheticCostModel)
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES

    def run(
        self,
        initial: SchematicState,
        *,
        observers: tuple[StageObserver, ...] = (),
    ) -> PipelineResult:
        """Expand every configured stage combination and select final quality."""

        if initial.stage != DrawingStage.INPUT:
            raise DrawingPipelineError("pipeline input must be an INPUT state")
        if initial.partitions or initial.placements or initial.ports or initial.routes:
            raise DrawingPipelineError(
                "pipeline INPUT state must not contain stage data"
            )

        context = StageContext(
            seed=self.seed,
            observers=observers,
            cost_model=self.cost_model,
            rules=self.rules,
        )
        input_snapshot = PipelineSnapshot(
            index=0,
            stage=DrawingStage.INPUT,
            algorithm=initial.algorithm,
            state=initial,
            cost=CostReport(stage=DrawingStage.INPUT, components=()),
        )
        frontier: tuple[_CandidatePath, ...] = (
            _CandidatePath(
                state=initial,
                snapshots=(input_snapshot,),
                order=(),
            ),
        )
        failures: list[str] = []

        frontier = _expand_stage(
            frontier,
            self.partitioners,
            DrawingStage.PARTITION,
            _run_partitioner,
            score_partition,
            context,
            failures,
        )
        frontier = _expand_stage(
            frontier,
            self.placers,
            DrawingStage.PLACE,
            _run_placer,
            score_placement,
            context,
            failures,
        )
        frontier = _expand_stage(
            frontier,
            self.routers,
            DrawingStage.ROUTE,
            _run_router,
            score_routing,
            context,
            failures,
        )
        frontier = _expand_stage(
            frontier,
            self.tidiers,
            DrawingStage.TIDY,
            _run_tidier,
            score_tidy,
            context,
            failures,
        )

        evaluated = tuple(
            (
                candidate,
                evaluate_quality_with_model(
                    candidate.state,
                    self.cost_model,
                    self.rules,
                ),
            )
            for candidate in frontier
        )
        selected, quality = min(
            evaluated,
            key=lambda item: (
                len(item[1].hard_violations),
                -item[1].score,
                sum(snapshot.cost.total for snapshot in item[0].snapshots[1:]),
                item[0].order,
            ),
        )
        return PipelineResult(
            snapshots=selected.snapshots,
            quality=quality,
            candidate_failures=tuple(failures),
        )


def build_pipeline(
    config: PipelineConfig | None = None,
    *,
    registry: AlgorithmRegistry | None = None,
    cost_model: AestheticCostModel | None = None,
    rules: DrawingRuleSet | None = None,
) -> SchematicPipeline:
    """Resolve named plugins, aesthetic objective, and drawing rule profile."""

    resolved = config or PipelineConfig()
    available = registry or built_in_registry()
    return SchematicPipeline(
        partitioners=tuple(
            _require_plugin(available.partitioners, name, "partitioner")
            for name in resolved.partitioners
        ),
        placers=tuple(
            _require_plugin(available.placers, name, "placer")
            for name in resolved.placers
        ),
        routers=tuple(
            _require_plugin(available.routers, name, "router")
            for name in resolved.routers
        ),
        tidiers=tuple(
            _require_plugin(available.tidiers, name, "tidier")
            for name in resolved.tidiers
        ),
        seed=resolved.seed,
        cost_model=cost_model or DefaultAestheticCostModel(),
        rules=rules or IEEE_PUBLICATION_RULES,
    )


def draw_subckt(
    subckt: Subckt,
    *,
    config: PipelineConfig | None = None,
    registry: AlgorithmRegistry | None = None,
    observers: tuple[StageObserver, ...] = (),
    cost_model: AestheticCostModel | None = None,
    net_role_rules: NetRoleRules | None = None,
    rules: DrawingRuleSet | None = None,
) -> PipelineResult:
    """Run the drawing portfolio from parsed CDL to a tidy grid state."""

    pipeline = build_pipeline(
        config,
        registry=registry,
        cost_model=cost_model,
        rules=rules,
    )
    initial = build_initial_state(subckt, net_role_rules=net_role_rules)
    return pipeline.run(initial, observers=observers)


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Results from comparing several complete pipeline configurations."""

    best_index: int
    candidates: tuple[PipelineResult, ...]

    @property
    def best(self) -> PipelineResult:
        """Return the legality-first best complete run."""

        return self.candidates[self.best_index]


def optimize_pipelines(
    initial: SchematicState,
    configs: tuple[PipelineConfig, ...],
    *,
    registry: AlgorithmRegistry | None = None,
    cost_model: AestheticCostModel | None = None,
    rules: DrawingRuleSet | None = None,
) -> OptimizationResult:
    """Compare configurations under one shared drawing rule profile."""

    if not configs:
        raise BeautySchConfigError("at least one pipeline config is required")
    candidates = tuple(
        build_pipeline(
            config,
            registry=registry,
            cost_model=cost_model,
            rules=rules,
        ).run(initial)
        for config in configs
    )
    best_index = min(
        range(len(candidates)),
        key=lambda index: (
            len(candidates[index].quality.hard_violations),
            -candidates[index].quality.score,
            index,
        ),
    )
    return OptimizationResult(best_index=best_index, candidates=candidates)


def _require_plugin[PluginT](
    plugins: dict[str, PluginT], name: str, kind: str
) -> PluginT:
    try:
        return plugins[name]
    except KeyError as exc:
        available = ", ".join(sorted(plugins)) or "<none>"
        raise BeautySchConfigError(
            f"unknown {kind} {name!r}; available: {available}"
        ) from exc


class _NamedAlgorithm(Protocol):
    @property
    def name(self) -> str:
        """Return the algorithm registry name."""


@dataclass(frozen=True, slots=True)
class _CandidatePath:
    state: SchematicState
    snapshots: tuple[PipelineSnapshot, ...]
    order: tuple[int, ...]


def _expand_stage[PluginT: _NamedAlgorithm](
    frontier: tuple[_CandidatePath, ...],
    algorithms: tuple[PluginT, ...],
    stage: DrawingStage,
    run_algorithm: Callable[[PluginT, SchematicState, StageContext], SchematicState],
    score: Callable[
        [SchematicState, AestheticCostModel, DrawingRuleSet],
        CostReport,
    ],
    context: StageContext,
    failures: list[str],
) -> tuple[_CandidatePath, ...]:
    if not algorithms:
        raise DrawingPipelineError(f"pipeline has no {stage.value} algorithm")

    expanded: list[_CandidatePath] = []
    for parent in frontier:
        for algorithm_index, algorithm in enumerate(algorithms):
            try:
                candidate = run_algorithm(algorithm, parent.state, context)
                _require_stage_contract(parent.state, candidate, stage, algorithm.name)
                report = score(candidate, context.cost_model, context.rules)
            except Exception as exc:
                failures.append(
                    f"{stage.value}:{algorithm.name}: {type(exc).__name__}: {exc}"
                )
                continue
            snapshot = PipelineSnapshot(
                index=len(parent.snapshots),
                stage=stage,
                algorithm=algorithm.name,
                state=candidate,
                cost=report,
            )
            expanded.append(
                _CandidatePath(
                    state=candidate,
                    snapshots=parent.snapshots + (snapshot,),
                    order=parent.order + (algorithm_index,),
                )
            )
    if not expanded:
        details = "; ".join(failures[-max(1, len(frontier) * len(algorithms)) :])
        raise DrawingPipelineError(
            f"all {stage.value} candidates failed" + (f": {details}" if details else "")
        )
    return tuple(expanded)


def _require_stage_contract(
    parent: SchematicState,
    candidate: SchematicState,
    expected: DrawingStage,
    algorithm: str,
) -> None:
    if candidate.stage != expected:
        raise DrawingPipelineError(
            f"plugin {algorithm!r} returned stage {candidate.stage}, "
            f"expected {expected}"
        )
    if candidate.algorithm != algorithm:
        raise DrawingPipelineError(
            f"plugin {algorithm!r} labeled its result {candidate.algorithm!r}"
        )
    if candidate.problem != parent.problem:
        raise DrawingPipelineError(f"plugin {algorithm!r} changed the drawing problem")
    if candidate.schema_version != parent.schema_version:
        raise DrawingPipelineError(f"plugin {algorithm!r} changed schema_version")

    if expected == DrawingStage.PARTITION:
        if candidate.placements != parent.placements:
            raise DrawingPipelineError(f"plugin {algorithm!r} changed placements")
        if candidate.ports != parent.ports:
            raise DrawingPipelineError(f"plugin {algorithm!r} changed ports")
        if candidate.routes != parent.routes:
            raise DrawingPipelineError(f"plugin {algorithm!r} changed routes")
        return
    if candidate.partitions != parent.partitions:
        raise DrawingPipelineError(f"plugin {algorithm!r} changed partitions")
    if expected == DrawingStage.PLACE:
        if candidate.routes != parent.routes:
            raise DrawingPipelineError(f"plugin {algorithm!r} changed routes")
        return
    if candidate.placements != parent.placements:
        raise DrawingPipelineError(f"plugin {algorithm!r} changed placements")
    if candidate.ports != parent.ports:
        raise DrawingPipelineError(f"plugin {algorithm!r} changed ports")


def _run_partitioner(
    algorithm: Partitioner,
    state: SchematicState,
    context: StageContext,
) -> SchematicState:
    return algorithm.partition(state, context)


def _run_placer(
    algorithm: Placer,
    state: SchematicState,
    context: StageContext,
) -> SchematicState:
    return algorithm.place(state, context)


def _run_router(
    algorithm: Router,
    state: SchematicState,
    context: StageContext,
) -> SchematicState:
    return algorithm.route(state, context)


def _run_tidier(
    algorithm: Tidier,
    state: SchematicState,
    context: StageContext,
) -> SchematicState:
    return algorithm.tidy(state, context)

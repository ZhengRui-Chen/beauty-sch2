"""Independent orchestration for semantic circuit-diagram synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field

from beauty_sch.drawing.ir import SchematicProblem
from beauty_sch.drawing.rules import IEEE_PUBLICATION_RULES, DrawingRuleSet
from beauty_sch.errors import BeautySchError
from beauty_sch.visual.contracts import (
    DiagramEvaluation,
    DiagramEvaluator,
    DiagramRepairer,
    JointSynthesizer,
    SemanticRecognizer,
    VisualArtifact,
    VisualContext,
    VisualEvent,
    VisualObserver,
    VisualPlanner,
    VisualStage,
)
from beauty_sch.visual.evaluation import AnalyticDiagramEvaluator
from beauty_sch.visual.planner import GrammarVisualPlanner
from beauty_sch.visual.program import RealizedDiagram, VisualProgram
from beauty_sch.visual.realizer import GrammarJointSynthesizer
from beauty_sch.visual.recognizer import StructuralSemanticRecognizer
from beauty_sch.visual.repair import AnalyticProgramRepairer
from beauty_sch.visual.semantic_ir import CircuitVisualIR, validate_semantic_ir


class SemanticDiagramPipelineError(BeautySchError):
    """Raised when no electrically and semantically evaluated scene exists."""


@dataclass(frozen=True, slots=True)
class SemanticPipelineConfig:
    """Named, independently replaceable plugins used by the visual compiler."""

    recognizers: tuple[str, ...] = ("structural-semantic",)
    planners: tuple[str, ...] = ("semantic-pretty-printer",)
    synthesizers: tuple[str, ...] = ("grammar-joint",)
    evaluators: tuple[str, ...] = ("analytic-lexicographic",)
    repairers: tuple[str, ...] = ("analytic-program-repair",)
    repair_rounds: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.repair_rounds < 0:
            raise ValueError("repair_rounds must be non-negative")


@dataclass(frozen=True, slots=True)
class VisualSnapshot:
    """One observable immutable compiler artifact."""

    index: int
    stage: VisualStage
    algorithm: str
    artifact: VisualArtifact
    parent_artifact_id: str | None = None


@dataclass(frozen=True, slots=True)
class VisualCandidate:
    """One completely synthesized and verified diagram candidate."""

    semantic: CircuitVisualIR
    program: VisualProgram
    diagram: RealizedDiagram
    evaluation: DiagramEvaluation
    recognizer: str
    planner: str
    synthesizer: str
    evaluator: str
    repair_round: int = 0


@dataclass(frozen=True, slots=True)
class VisualCandidateFailure:
    """One plugin-boundary failure retained for portfolio diagnosis."""

    stage: VisualStage
    algorithm: str
    parent_artifact_id: str | None
    message: str


@dataclass(frozen=True, slots=True)
class SemanticPipelineResult:
    """All intermediate artifacts, candidates, failures, and selected scene."""

    snapshots: tuple[VisualSnapshot, ...]
    candidates: tuple[VisualCandidate, ...]
    selected: VisualCandidate
    failures: tuple[VisualCandidateFailure, ...] = ()

    @property
    def final_diagram(self) -> RealizedDiagram:
        """Return the lexicographically selected complete diagram."""

        return self.selected.diagram

    @property
    def evaluation(self) -> DiagramEvaluation:
        """Return the selected candidate's analytic report."""

        return self.selected.evaluation


@dataclass(slots=True)
class VisualAlgorithmRegistry:
    """Replaceable mappings for every semantic synthesis stage."""

    recognizers: dict[str, SemanticRecognizer] = field(default_factory=dict)
    planners: dict[str, VisualPlanner] = field(default_factory=dict)
    synthesizers: dict[str, JointSynthesizer] = field(default_factory=dict)
    evaluators: dict[str, DiagramEvaluator] = field(default_factory=dict)
    repairers: dict[str, DiagramRepairer] = field(default_factory=dict)

    def register_recognizer(self, plugin: SemanticRecognizer) -> None:
        """Register or replace a semantic recognizer."""

        self.recognizers[plugin.name] = plugin

    def register_planner(self, plugin: VisualPlanner) -> None:
        """Register or replace a visual grammar planner."""

        self.planners[plugin.name] = plugin

    def register_synthesizer(self, plugin: JointSynthesizer) -> None:
        """Register or replace a joint geometry synthesizer."""

        self.synthesizers[plugin.name] = plugin

    def register_evaluator(self, plugin: DiagramEvaluator) -> None:
        """Register or replace a lexicographic evaluator."""

        self.evaluators[plugin.name] = plugin

    def register_repairer(self, plugin: DiagramRepairer) -> None:
        """Register or replace a reversible program repairer."""

        self.repairers[plugin.name] = plugin


def built_in_visual_registry() -> VisualAlgorithmRegistry:
    """Return a fresh registry containing the baseline semantic compiler."""

    registry = VisualAlgorithmRegistry()
    registry.register_recognizer(StructuralSemanticRecognizer())
    registry.register_planner(GrammarVisualPlanner())
    registry.register_synthesizer(GrammarJointSynthesizer())
    registry.register_evaluator(AnalyticDiagramEvaluator())
    registry.register_repairer(AnalyticProgramRepairer())
    return registry


@dataclass(frozen=True, slots=True)
class SemanticDiagramPipeline:
    """Portfolio semantic compiler with strict lexicographic selection."""

    recognizers: tuple[SemanticRecognizer, ...]
    planners: tuple[VisualPlanner, ...]
    synthesizers: tuple[JointSynthesizer, ...]
    evaluators: tuple[DiagramEvaluator, ...]
    repairers: tuple[DiagramRepairer, ...] = ()
    repair_rounds: int = 1
    seed: int = 0
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES

    def run(
        self,
        problem: SchematicProblem,
        *,
        observers: tuple[VisualObserver, ...] = (),
    ) -> SemanticPipelineResult:
        """Recognize, plan, jointly synthesize, repair, and verify ``problem``."""

        snapshots: list[VisualSnapshot] = []

        def collect(event: VisualEvent) -> None:
            snapshots.append(
                VisualSnapshot(
                    index=len(snapshots),
                    stage=event.stage,
                    algorithm=event.algorithm,
                    artifact=event.artifact,
                    parent_artifact_id=event.parent_artifact_id,
                )
            )

        context = VisualContext(
            seed=self.seed,
            observers=(collect, *observers),
            rules=self.rules,
        )
        failures: list[VisualCandidateFailure] = []
        candidates: list[VisualCandidate] = []
        for recognizer in self.recognizers:
            try:
                semantics = recognizer.recognize(problem, context)
            except Exception as error:
                failures.append(
                    _failure(VisualStage.SEMANTIC, recognizer.name, None, error)
                )
                continue
            for semantic in semantics:
                issues = validate_semantic_ir(semantic)
                if issues:
                    failures.append(
                        VisualCandidateFailure(
                            VisualStage.SEMANTIC,
                            recognizer.name,
                            semantic.interpretation_id,
                            "; ".join(
                                f"{issue.code}@{issue.path}" for issue in issues[:8]
                            ),
                        )
                    )
                    continue
                context.emit(
                    stage=VisualStage.SEMANTIC,
                    algorithm=recognizer.name,
                    iteration=len(snapshots),
                    artifact=semantic,
                )
                self._expand_semantic(
                    semantic,
                    recognizer.name,
                    context,
                    candidates,
                    failures,
                )

        if not candidates:
            detail = "; ".join(item.message for item in failures[-5:])
            raise SemanticDiagramPipelineError(
                "no complete semantic diagram candidate"
                + (f": {detail}" if detail else "")
            )

        selected = min(candidates, key=_candidate_key)
        for repair_round in range(1, self.repair_rounds + 1):
            repaired = self._repair_selected(
                selected,
                repair_round,
                context,
                failures,
            )
            if not repaired:
                break
            candidates.extend(repaired)
            selected = min((selected, *repaired), key=_candidate_key)

        return SemanticPipelineResult(
            snapshots=tuple(snapshots),
            candidates=tuple(sorted(candidates, key=_candidate_key)),
            selected=selected,
            failures=tuple(failures),
        )

    def _expand_semantic(
        self,
        semantic: CircuitVisualIR,
        recognizer_name: str,
        context: VisualContext,
        candidates: list[VisualCandidate],
        failures: list[VisualCandidateFailure],
    ) -> None:
        """Expand every planner/synthesizer/evaluator combination."""

        for planner in self.planners:
            try:
                programs = planner.plan(semantic, context)
            except Exception as error:
                failures.append(
                    _failure(
                        VisualStage.PLAN,
                        planner.name,
                        semantic.interpretation_id,
                        error,
                    )
                )
                continue
            for program in programs:
                self._expand_program(
                    semantic,
                    program,
                    recognizer_name,
                    planner.name,
                    repair_round=0,
                    context=context,
                    candidates=candidates,
                    failures=failures,
                )

    def _expand_program(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        recognizer_name: str,
        planner_name: str,
        *,
        repair_round: int,
        context: VisualContext,
        candidates: list[VisualCandidate],
        failures: list[VisualCandidateFailure],
    ) -> None:
        """Jointly realize and verify one visual program with all plugins."""

        for synthesizer in self.synthesizers:
            try:
                diagrams = synthesizer.synthesize(semantic, program, context)
            except Exception as error:
                failures.append(
                    _failure(
                        VisualStage.REALIZE,
                        synthesizer.name,
                        program.program_id,
                        error,
                    )
                )
                continue
            for diagram in diagrams:
                for evaluator in self.evaluators:
                    try:
                        report = evaluator.evaluate(
                            semantic,
                            program,
                            diagram,
                            context,
                        )
                    except Exception as error:
                        failures.append(
                            _failure(
                                VisualStage.VERIFY,
                                evaluator.name,
                                diagram.realization_id,
                                error,
                            )
                        )
                        continue
                    context.emit(
                        stage=VisualStage.VERIFY,
                        algorithm=evaluator.name,
                        iteration=len(candidates),
                        artifact=report,
                        parent_artifact_id=diagram.realization_id,
                    )
                    candidates.append(
                        VisualCandidate(
                            semantic,
                            program,
                            diagram,
                            report,
                            recognizer_name,
                            planner_name,
                            synthesizer.name,
                            evaluator.name,
                            repair_round,
                        )
                    )

    def _repair_selected(
        self,
        selected: VisualCandidate,
        repair_round: int,
        context: VisualContext,
        failures: list[VisualCandidateFailure],
    ) -> tuple[VisualCandidate, ...]:
        """Run one reversible repair round from the current best candidate."""

        repaired: list[VisualCandidate] = []
        for repairer in self.repairers:
            try:
                programs = repairer.repair(
                    selected.diagram,
                    selected.program,
                    selected.evaluation,
                    context,
                )
            except Exception as error:
                failures.append(
                    _failure(
                        VisualStage.REPAIR,
                        repairer.name,
                        selected.diagram.realization_id,
                        error,
                    )
                )
                continue
            for program in programs:
                self._expand_program(
                    selected.semantic,
                    program,
                    selected.recognizer,
                    f"{selected.planner}+{repairer.name}",
                    repair_round=repair_round,
                    context=context,
                    candidates=repaired,
                    failures=failures,
                )
        return tuple(repaired)


def build_semantic_pipeline(
    config: SemanticPipelineConfig | None = None,
    *,
    registry: VisualAlgorithmRegistry | None = None,
    rules: DrawingRuleSet | None = None,
) -> SemanticDiagramPipeline:
    """Resolve named plugins into an independent semantic diagram pipeline."""

    resolved = config or SemanticPipelineConfig()
    available = registry or built_in_visual_registry()
    return SemanticDiagramPipeline(
        recognizers=_resolve_plugins(
            "recognizer", resolved.recognizers, available.recognizers
        ),
        planners=_resolve_plugins("planner", resolved.planners, available.planners),
        synthesizers=_resolve_plugins(
            "synthesizer", resolved.synthesizers, available.synthesizers
        ),
        evaluators=_resolve_plugins(
            "evaluator", resolved.evaluators, available.evaluators
        ),
        repairers=_resolve_plugins("repairer", resolved.repairers, available.repairers),
        repair_rounds=resolved.repair_rounds,
        seed=resolved.seed,
        rules=rules or IEEE_PUBLICATION_RULES,
    )


def synthesize_problem(
    problem: SchematicProblem,
    *,
    config: SemanticPipelineConfig | None = None,
    registry: VisualAlgorithmRegistry | None = None,
    rules: DrawingRuleSet | None = None,
    observers: tuple[VisualObserver, ...] = (),
) -> SemanticPipelineResult:
    """Build and run the semantic visual compiler for one drawing problem."""

    return build_semantic_pipeline(
        config,
        registry=registry,
        rules=rules,
    ).run(problem, observers=observers)


def _resolve_plugins[PluginT](
    kind: str,
    names: tuple[str, ...],
    available: dict[str, PluginT],
) -> tuple[PluginT, ...]:
    """Resolve plugin names with an explicit configuration error."""

    missing = tuple(name for name in names if name not in available)
    if missing:
        raise ValueError(f"unknown visual {kind} plugins: {', '.join(missing)}")
    if not names and kind != "repairer":
        raise ValueError(f"at least one visual {kind} is required")
    return tuple(available[name] for name in names)


def _failure(
    stage: VisualStage,
    algorithm: str,
    parent_artifact_id: str | None,
    error: Exception,
) -> VisualCandidateFailure:
    """Capture one plugin exception without losing its concrete type."""

    return VisualCandidateFailure(
        stage,
        algorithm,
        parent_artifact_id,
        f"{type(error).__name__}: {error}",
    )


def _candidate_key(
    candidate: VisualCandidate,
) -> tuple[tuple[int, int, float, float, float, float, str], int, str]:
    """Return deterministic strict-priority candidate ordering."""

    return (
        candidate.evaluation.selection_key,
        candidate.repair_round,
        candidate.diagram.realization_id,
    )

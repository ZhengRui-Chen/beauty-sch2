"""Plugin contracts, observable events, and lexicographic evaluation records.

These contracts form a pipeline parallel to the legacy partition/place/route
flow.  Recognizers and planners may produce portfolios, while a joint
synthesizer is explicitly allowed to choose placement, orientation, routes,
labels, and ports together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from beauty_sch.drawing.ir import SchematicProblem
from beauty_sch.drawing.rules import IEEE_PUBLICATION_RULES, DrawingRuleSet
from beauty_sch.visual.program import (
    ProgramNodeRef,
    RealizedDiagram,
    VisualProgram,
)
from beauty_sch.visual.semantic_ir import (
    CircuitVisualIR,
    SemanticSubjectRef,
    TerminalRef,
)


class VisualStage(StrEnum):
    """Observable stages of semantic visual synthesis."""

    SEMANTIC = "semantic"
    PLAN = "plan"
    REALIZE = "realize"
    REPAIR = "repair"
    VERIFY = "verify"


class EvaluationTier(StrEnum):
    """Strict priority tiers used for candidate comparison."""

    ELECTRICAL = "electrical"
    SEMANTIC = "semantic"
    AMBIGUITY = "ambiguity"
    MAIN_FLOW = "main_flow"
    VISUAL = "visual"
    COMPACTNESS = "compactness"


type EvaluationSubjectRef = SemanticSubjectRef | ProgramNodeRef | TerminalRef


@dataclass(frozen=True, slots=True)
class EvaluationFinding:
    """One explainable required or preferred diagram-quality finding."""

    code: str
    tier: EvaluationTier
    required: bool
    value: float = 0.0
    subjects: tuple[EvaluationSubjectRef, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.code or self.code != self.code.strip():
            raise ValueError("finding code must be a non-empty, unpadded string")
        if not math.isfinite(self.value) or self.value < 0.0:
            raise ValueError("finding value must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class TierEvaluation:
    """Aggregate cost and evidence within one lexicographic tier."""

    tier: EvaluationTier
    cost: float
    findings: tuple[EvaluationFinding, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.cost) or self.cost < 0.0:
            raise ValueError("tier cost must be finite and non-negative")
        if any(finding.tier != self.tier for finding in self.findings):
            raise ValueError("tier evaluation contains a finding from another tier")

    @property
    def required_violation_count(self) -> int:
        """Return the number of required findings in this tier."""

        return sum(finding.required for finding in self.findings)


@dataclass(frozen=True, slots=True)
class DiagramEvaluation:
    """Lexicographic evaluation of one realized diagram candidate."""

    realization_id: str
    tiers: tuple[TierEvaluation, ...]

    def __post_init__(self) -> None:
        if (
            not self.realization_id
            or self.realization_id != self.realization_id.strip()
        ):
            raise ValueError("evaluation realization id must be non-empty and unpadded")
        tier_names = tuple(item.tier for item in self.tiers)
        if len(tier_names) != len(set(tier_names)):
            raise ValueError("evaluation tiers must be unique")

    def tier(self, tier: EvaluationTier) -> TierEvaluation | None:
        """Return one tier report, or ``None`` when it was not evaluated."""

        for item in self.tiers:
            if item.tier == tier:
                return item
        return None

    @property
    def selection_key(self) -> tuple[int, int, float, float, float, float, str]:
        """Return the strict correctness-to-compactness candidate ordering.

        Missing tiers rank as incomplete rather than silently receiving a zero
        cost.  Within a tier, evaluators may aggregate several analytic metrics;
        costs in later tiers can never compensate for earlier violations.
        """

        return (
            self._required_count(EvaluationTier.ELECTRICAL),
            self._required_count(EvaluationTier.SEMANTIC),
            self._tier_cost(EvaluationTier.AMBIGUITY),
            self._tier_cost(EvaluationTier.MAIN_FLOW),
            self._tier_cost(EvaluationTier.VISUAL),
            self._tier_cost(EvaluationTier.COMPACTNESS),
            self.realization_id,
        )

    def _required_count(self, tier: EvaluationTier) -> int:
        """Return required findings, treating a missing required tier as invalid."""

        report = self.tier(tier)
        return report.required_violation_count if report is not None else 1

    def _tier_cost(self, tier: EvaluationTier) -> float:
        """Return one soft cost, treating a missing tier as incomplete."""

        report = self.tier(tier)
        return report.cost if report is not None else math.inf


type VisualArtifact = (
    CircuitVisualIR | VisualProgram | RealizedDiagram | DiagramEvaluation
)


@dataclass(frozen=True, slots=True)
class VisualEvent:
    """One observable semantic, planning, synthesis, repair, or verify artifact."""

    stage: VisualStage
    algorithm: str
    iteration: int
    artifact: VisualArtifact
    parent_artifact_id: str | None = None


class VisualObserver(Protocol):
    """Receives immutable visual-synthesis events without influencing search."""

    def __call__(self, event: VisualEvent) -> None:
        """Observe one intermediate artifact."""


@dataclass(frozen=True, slots=True)
class VisualContext:
    """Deterministic policy and observation context shared by visual plugins."""

    seed: int = 0
    observers: tuple[VisualObserver, ...] = ()
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES

    def emit(
        self,
        *,
        stage: VisualStage,
        algorithm: str,
        iteration: int,
        artifact: VisualArtifact,
        parent_artifact_id: str | None = None,
    ) -> None:
        """Publish one immutable intermediate artifact to every observer."""

        event = VisualEvent(
            stage=stage,
            algorithm=algorithm,
            iteration=iteration,
            artifact=artifact,
            parent_artifact_id=parent_artifact_id,
        )
        for observer in self.observers:
            observer(event)


class SemanticRecognizer(Protocol):
    """Plugin that produces alternative semantic interpretations."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def recognize(
        self,
        problem: SchematicProblem,
        context: VisualContext,
    ) -> tuple[CircuitVisualIR, ...]:
        """Recognize zero or more coherent interpretations of ``problem``."""


class VisualPlanner(Protocol):
    """Plugin that compiles semantics into coordinate-free visual programs."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def plan(
        self,
        semantic: CircuitVisualIR,
        context: VisualContext,
    ) -> tuple[VisualProgram, ...]:
        """Produce alternative visual grammar programs."""


class JointSynthesizer(Protocol):
    """Plugin that realizes placement and connection geometry jointly."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def synthesize(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        context: VisualContext,
    ) -> tuple[RealizedDiagram, ...]:
        """Jointly realize coordinates, orientations, routes, labels, and ports."""


class DiagramEvaluator(Protocol):
    """Plugin that evaluates a realization under lexicographic priorities."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def evaluate(
        self,
        semantic: CircuitVisualIR,
        program: VisualProgram,
        candidate: RealizedDiagram,
        context: VisualContext,
    ) -> DiagramEvaluation:
        """Evaluate one realization without mutating it."""


class DiagramRepairer(Protocol):
    """Plugin that proposes revised visual programs from analytic findings."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def repair(
        self,
        candidate: RealizedDiagram,
        program: VisualProgram,
        report: DiagramEvaluation,
        context: VisualContext,
    ) -> tuple[VisualProgram, ...]:
        """Return reversible repair candidates for another joint synthesis."""

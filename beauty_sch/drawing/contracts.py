"""Typed plugin contracts and observation events for drawing stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from beauty_sch.drawing.costs import AestheticCostModel, DefaultAestheticCostModel
from beauty_sch.drawing.ir import DrawingStage, SchematicState
from beauty_sch.drawing.rules import IEEE_PUBLICATION_RULES, DrawingRuleSet


@dataclass(frozen=True, slots=True)
class StageEvent:
    """An observable candidate or iteration produced inside a stage."""

    stage: DrawingStage
    algorithm: str
    iteration: int
    state: SchematicState


class StageObserver(Protocol):
    """Receives immutable stage events without influencing the algorithm."""

    def __call__(self, event: StageEvent) -> None:
        """Observe one stage event."""


@dataclass(frozen=True, slots=True)
class StageContext:
    """Deterministic execution context shared by stage algorithms."""

    seed: int = 0
    observers: tuple[StageObserver, ...] = ()
    cost_model: AestheticCostModel = DefaultAestheticCostModel()
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES

    def emit(
        self,
        *,
        stage: DrawingStage,
        algorithm: str,
        iteration: int,
        state: SchematicState,
    ) -> None:
        """Publish an immutable intermediate candidate to all observers."""

        event = StageEvent(
            stage=stage,
            algorithm=algorithm,
            iteration=iteration,
            state=state,
        )
        for observer in self.observers:
            observer(event)


class Partitioner(Protocol):
    """Plugin protocol for circuit partitioning."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Produce a complete, non-overlapping primitive partition."""


class Placer(Protocol):
    """Plugin protocol for grid placement."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def place(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Place all primitives and cell ports on the grid."""


class Router(Protocol):
    """Plugin protocol for orthogonal net routing."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Connect placed terminals with explicit grid routes."""


class Tidier(Protocol):
    """Plugin protocol for topology-preserving final cleanup."""

    @property
    def name(self) -> str:
        """Return the stable registry name."""

    def tidy(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Polish a routed state without changing electrical topology."""

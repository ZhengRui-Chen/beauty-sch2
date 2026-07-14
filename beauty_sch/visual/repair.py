"""Reversible analytic repairs for complete semantic diagram candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace

from beauty_sch.visual.contracts import (
    DiagramEvaluation,
    EvaluationTier,
    VisualContext,
    VisualStage,
)
from beauty_sch.visual.program import (
    ComposeNode,
    CompositionOp,
    ConnectionEncoding,
    Corridor,
    FeedbackNode,
    RealizedDiagram,
    VisualProgram,
)


@dataclass(frozen=True, slots=True)
class AnalyticProgramRepairer:
    """Propose small grammar changes justified by evaluator findings.

    Repairs operate on the coordinate-free program, never on SVG geometry.
    The joint synthesizer must realize each proposal again and the
    lexicographic evaluator may reject it.  This makes every action reversible
    and prevents a compactness improvement from hiding a semantic regression.
    """

    name: str = "analytic-program-repair"

    def repair(
        self,
        candidate: RealizedDiagram,
        program: VisualProgram,
        report: DiagramEvaluation,
        context: VisualContext,
    ) -> tuple[VisualProgram, ...]:
        """Return corridor, docking, and low-priority-label alternatives."""

        proposals: list[VisualProgram] = []
        ambiguity = report.tier(EvaluationTier.AMBIGUITY)
        semantic = report.tier(EvaluationTier.SEMANTIC)
        has_ambiguity = ambiguity is not None and ambiguity.cost > 0.0
        has_feedback_failure = semantic is not None and any(
            finding.code == "semantic.feedback_corridor"
            for finding in semantic.findings
        )

        if has_ambiguity or has_feedback_failure:
            flipped_nodes = tuple(
                replace(node, corridor=_opposite_corridor(node.corridor))
                if isinstance(node, FeedbackNode)
                else node
                for node in program.nodes
            )
            if flipped_nodes != program.nodes:
                proposals.append(
                    replace(
                        program,
                        program_id=f"{program.program_id}:repair-corridor",
                        nodes=flipped_nodes,
                    )
                )

        if has_ambiguity:
            swapped_nodes = tuple(
                replace(node, children=tuple(reversed(node.children)))
                if isinstance(node, ComposeNode)
                and node.operator == CompositionOp.VSTACK
                and node.node_id.startswith("dock-controls")
                else node
                for node in program.nodes
            )
            if swapped_nodes != program.nodes:
                proposals.append(
                    replace(
                        program,
                        program_id=f"{program.program_id}:repair-docking",
                        nodes=swapped_nodes,
                    )
                )

            already_labelled = {
                intent.net.name
                for intent in program.connections
                if intent.encoding == ConnectionEncoding.LOCAL_LABEL
            }
            labelled_connections = tuple(
                replace(intent, encoding=ConnectionEncoding.LOCAL_LABEL)
                if intent.encoding == ConnectionEncoding.BACKBONE
                and intent.importance < 80
                and intent.net.name not in already_labelled
                else intent
                for intent in program.connections
            )
            if labelled_connections != program.connections:
                proposals.append(
                    replace(
                        program,
                        program_id=f"{program.program_id}:repair-control-labels",
                        connections=labelled_connections,
                    )
                )

        unique: dict[str, VisualProgram] = {}
        for proposal in proposals:
            unique[proposal.program_id] = proposal
        result = tuple(unique[key] for key in sorted(unique))
        for iteration, proposal in enumerate(result):
            context.emit(
                stage=VisualStage.REPAIR,
                algorithm=self.name,
                iteration=iteration,
                artifact=proposal,
                parent_artifact_id=candidate.realization_id,
            )
        return result


def _opposite_corridor(corridor: Corridor) -> Corridor:
    """Return the corresponding corridor on the other side of the body."""

    return {
        Corridor.ABOVE: Corridor.BELOW,
        Corridor.BELOW: Corridor.ABOVE,
        Corridor.OUTSIDE_TOP: Corridor.OUTSIDE_BOTTOM,
        Corridor.OUTSIDE_BOTTOM: Corridor.OUTSIDE_TOP,
        Corridor.INLINE: Corridor.INLINE,
    }[corridor]

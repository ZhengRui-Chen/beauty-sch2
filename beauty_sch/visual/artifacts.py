"""Write inspectable artifacts for every semantic visual-compiler stage."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from beauty_sch.drawing.render import SvgRenderer
from beauty_sch.visual.contracts import DiagramEvaluation, VisualArtifact
from beauty_sch.visual.evaluation import realized_diagram_state
from beauty_sch.visual.pipeline import SemanticPipelineResult
from beauty_sch.visual.program import RealizedDiagram
from beauty_sch.visual.serialization import artifact_digest, artifact_to_dict


@dataclass(frozen=True, slots=True)
class VisualArtifactPaths:
    """Paths written for one semantic pipeline result."""

    output_dir: Path
    final_svg: Path
    summary_json: Path
    snapshot_files: tuple[Path, ...]


def write_semantic_pipeline_artifacts(
    result: SemanticPipelineResult,
    output_dir: Path,
    *,
    renderer: SvgRenderer | None = None,
) -> VisualArtifactPaths:
    """Write selected and intermediate JSON/SVG artifacts to ``output_dir``."""

    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = output_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    resolved_renderer = renderer or SvgRenderer()

    snapshot_files: list[Path] = []
    event_index: list[dict[str, str | int | None]] = []
    for snapshot in result.snapshots:
        stem = (
            f"{snapshot.index:03d}-{snapshot.stage.value}-"
            f"{_safe_name(snapshot.algorithm)}"
        )
        json_path = snapshots_dir / f"{stem}.json"
        _write_artifact(json_path, snapshot.artifact)
        snapshot_files.append(json_path)
        svg_path: Path | None = None
        if isinstance(snapshot.artifact, RealizedDiagram):
            svg_path = snapshots_dir / f"{stem}.svg"
            resolved_renderer.write(
                realized_diagram_state(snapshot.artifact),
                svg_path,
            )
            snapshot_files.append(svg_path)
        event_index.append(
            {
                "index": snapshot.index,
                "stage": snapshot.stage.value,
                "algorithm": snapshot.algorithm,
                "parent_artifact_id": snapshot.parent_artifact_id,
                "digest": artifact_digest(snapshot.artifact),
                "json": str(json_path.relative_to(output_dir)),
                "svg": str(svg_path.relative_to(output_dir)) if svg_path else None,
            }
        )

    selected = result.selected
    selected_artifacts: tuple[tuple[str, VisualArtifact], ...] = (
        ("semantic.json", selected.semantic),
        ("program.json", selected.program),
        ("diagram.json", selected.diagram),
        ("evaluation.json", selected.evaluation),
    )
    for filename, artifact in selected_artifacts:
        _write_artifact(output_dir / filename, artifact)

    final_svg = output_dir / "final.svg"
    resolved_renderer.write(
        realized_diagram_state(selected.diagram),
        final_svg,
    )
    events_path = output_dir / "events.json"
    events_path.write_text(
        json.dumps(event_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary_json = output_dir / "result.json"
    summary = {
        "cell": selected.diagram.problem.cell_name,
        "selected": {
            "realization_id": selected.diagram.realization_id,
            "program_id": selected.program.program_id,
            "recognizer": selected.recognizer,
            "planner": selected.planner,
            "synthesizer": selected.synthesizer,
            "evaluator": selected.evaluator,
            "repair_round": selected.repair_round,
            "selection_key": list(selected.evaluation.selection_key),
            "tiers": _tier_summary(selected.evaluation),
        },
        "candidate_count": len(result.candidates),
        "candidates": [
            {
                "realization_id": candidate.diagram.realization_id,
                "program_id": candidate.program.program_id,
                "repair_round": candidate.repair_round,
                "selection_key": list(candidate.evaluation.selection_key),
                "tiers": _tier_summary(candidate.evaluation),
            }
            for candidate in result.candidates
        ],
        "failures": [
            {
                "stage": failure.stage.value,
                "algorithm": failure.algorithm,
                "parent_artifact_id": failure.parent_artifact_id,
                "message": failure.message,
            }
            for failure in result.failures
        ],
        "events": str(events_path.relative_to(output_dir)),
        "final_svg": str(final_svg.relative_to(output_dir)),
    }
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return VisualArtifactPaths(
        output_dir=output_dir,
        final_svg=final_svg,
        summary_json=summary_json,
        snapshot_files=tuple(snapshot_files),
    )


def _write_artifact(path: Path, artifact: VisualArtifact) -> None:
    """Write one canonical, tagged visual artifact as readable JSON."""

    path.write_text(
        json.dumps(artifact_to_dict(artifact), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _tier_summary(evaluation: DiagramEvaluation) -> dict[str, object]:
    """Return compact tier costs and finding codes for result metadata."""

    return {
        tier.tier.value: {
            "cost": tier.cost,
            "required_violations": tier.required_violation_count,
            "findings": [finding.code for finding in tier.findings],
        }
        for tier in evaluation.tiers
    }


def _safe_name(value: str) -> str:
    """Return a filesystem-safe stable artifact component."""

    result = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return result or "algorithm"

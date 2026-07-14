"""Stable JSON serialization for drawing states, costs, and run summaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.costs import CostReport, QualityReport
from beauty_sch.drawing.ir import (
    SCHEMA_VERSION,
    DevicePlacement,
    DrawingNet,
    DrawingStage,
    GridPoint,
    NetLabel,
    NetRoute,
    Orientation,
    Partition,
    PortPlacement,
    PortSide,
    Primitive,
    PrimitivePin,
    SchematicProblem,
    SchematicState,
    WirePath,
)
from beauty_sch.drawing.pipeline import PipelineResult


def state_to_dict(state: SchematicState) -> dict[str, object]:
    """Convert a drawing state to a canonical JSON-compatible dictionary."""

    return {
        "schema_version": state.schema_version,
        "stage": state.stage.value,
        "algorithm": state.algorithm,
        "cell_name": state.problem.cell_name,
        "ports_order": list(state.problem.ports),
        "primitives": [
            {
                "name": primitive.name,
                "kind": primitive.kind.value,
                "model": primitive.model,
                "pins": [
                    {"terminal": pin.terminal, "net": pin.net} for pin in primitive.pins
                ],
                "params": [
                    {"name": name, "value": value} for name, value in primitive.params
                ],
            }
            for primitive in state.problem.primitives
        ],
        "nets": [
            {
                "name": net.name,
                "role": net.role.value,
                "is_port": net.is_port,
            }
            for net in state.problem.nets
        ],
        "partitions": [
            {"name": partition.name, "members": list(partition.members)}
            for partition in state.partitions
        ],
        "placements": [
            {
                "device": placement.device,
                "center": _point_to_dict(placement.center),
                "orientation": placement.orientation.value,
            }
            for placement in state.placements
        ],
        "port_placements": [
            {
                "net": port.net,
                "point": _point_to_dict(port.point),
                "side": port.side.value,
            }
            for port in state.ports
        ],
        "routes": [
            {
                "net": route.net,
                "paths": [
                    [_point_to_dict(point) for point in path.points]
                    for path in route.paths
                ],
                "junctions": [_point_to_dict(point) for point in route.junctions],
                "unrouted_terminals": list(route.unrouted_terminals),
                "labels": [
                    {
                        "point": _point_to_dict(label.point),
                        "text": label.text,
                        "side": label.side.value,
                        "display_text": label.display_text,
                    }
                    for label in route.labels
                ],
                "hidden_terminals": list(route.hidden_terminals),
            }
            for route in state.routes
        ],
        "annotations": [
            {"key": key, "value": value} for key, value in state.annotations
        ],
    }


def state_from_dict(data: object) -> SchematicState:
    """Reconstruct a drawing state from ``state_to_dict`` output."""

    root = _expect_dict(data, "state")
    schema_version = _expect_int(root.get("schema_version"), "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported drawing schema {schema_version}; expected {SCHEMA_VERSION}"
        )

    primitives: list[Primitive] = []
    for item in _expect_list(root.get("primitives"), "primitives"):
        raw = _expect_dict(item, "primitive")
        pins = tuple(
            PrimitivePin(
                terminal=_expect_str(
                    _expect_dict(pin, "pin").get("terminal"), "pin.terminal"
                ),
                net=_expect_str(_expect_dict(pin, "pin").get("net"), "pin.net"),
            )
            for pin in _expect_list(raw.get("pins"), "primitive.pins")
        )
        params = tuple(
            (
                _expect_str(_expect_dict(param, "param").get("name"), "param.name"),
                _expect_str(_expect_dict(param, "param").get("value"), "param.value"),
            )
            for param in _expect_list(raw.get("params"), "primitive.params")
        )
        primitives.append(
            Primitive(
                name=_expect_str(raw.get("name"), "primitive.name"),
                kind=DeviceKind(_expect_str(raw.get("kind"), "primitive.kind")),
                model=_expect_str(raw.get("model"), "primitive.model"),
                pins=pins,
                params=params,
            )
        )

    nets = tuple(
        DrawingNet(
            name=_expect_str(_expect_dict(item, "net").get("name"), "net.name"),
            role=NetRole(
                _expect_str(_expect_dict(item, "net").get("role"), "net.role")
            ),
            is_port=_expect_bool(
                _expect_dict(item, "net").get("is_port"), "net.is_port"
            ),
        )
        for item in _expect_list(root.get("nets"), "nets")
    )
    problem = SchematicProblem(
        cell_name=_expect_str(root.get("cell_name"), "cell_name"),
        ports=tuple(
            _expect_str(item, "ports_order item")
            for item in _expect_list(root.get("ports_order"), "ports_order")
        ),
        primitives=tuple(primitives),
        nets=nets,
    )
    partitions = tuple(
        Partition(
            name=_expect_str(
                _expect_dict(item, "partition").get("name"), "partition.name"
            ),
            members=tuple(
                _expect_str(member, "partition member")
                for member in _expect_list(
                    _expect_dict(item, "partition").get("members"),
                    "partition.members",
                )
            ),
        )
        for item in _expect_list(root.get("partitions"), "partitions")
    )
    placements = tuple(
        DevicePlacement(
            device=_expect_str(
                _expect_dict(item, "placement").get("device"), "placement.device"
            ),
            center=_point_from_object(
                _expect_dict(item, "placement").get("center"), "placement.center"
            ),
            orientation=Orientation(
                _expect_str(
                    _expect_dict(item, "placement").get("orientation"),
                    "placement.orientation",
                )
            ),
        )
        for item in _expect_list(root.get("placements"), "placements")
    )
    ports = tuple(
        PortPlacement(
            net=_expect_str(
                _expect_dict(item, "port placement").get("net"),
                "port_placement.net",
            ),
            point=_point_from_object(
                _expect_dict(item, "port placement").get("point"),
                "port_placement.point",
            ),
            side=PortSide(
                _expect_str(
                    _expect_dict(item, "port placement").get("side"),
                    "port_placement.side",
                )
            ),
        )
        for item in _expect_list(root.get("port_placements"), "port_placements")
    )
    routes: list[NetRoute] = []
    for item in _expect_list(root.get("routes"), "routes"):
        raw = _expect_dict(item, "route")
        paths = tuple(
            WirePath(
                points=tuple(
                    _point_from_object(point, "route point")
                    for point in _expect_list(path, "route path")
                )
            )
            for path in _expect_list(raw.get("paths"), "route.paths")
        )
        routes.append(
            NetRoute(
                net=_expect_str(raw.get("net"), "route.net"),
                paths=paths,
                junctions=tuple(
                    _point_from_object(point, "route junction")
                    for point in _expect_list(raw.get("junctions"), "route.junctions")
                ),
                unrouted_terminals=tuple(
                    _expect_str(label, "unrouted terminal")
                    for label in _expect_list(
                        raw.get("unrouted_terminals"), "route.unrouted_terminals"
                    )
                ),
                labels=tuple(
                    NetLabel(
                        point=_point_from_object(
                            _expect_dict(label, "route label").get("point"),
                            "route label.point",
                        ),
                        text=_expect_str(
                            _expect_dict(label, "route label").get("text"),
                            "route label.text",
                        ),
                        side=PortSide(
                            _expect_str(
                                _expect_dict(label, "route label").get("side"),
                                "route label.side",
                            )
                        ),
                        display_text=(
                            None
                            if _expect_dict(label, "route label").get("display_text")
                            is None
                            else _expect_str(
                                _expect_dict(label, "route label").get("display_text"),
                                "route label.display_text",
                            )
                        ),
                    )
                    for label in _expect_list(raw.get("labels", []), "route.labels")
                ),
                hidden_terminals=tuple(
                    _expect_str(label, "hidden terminal")
                    for label in _expect_list(
                        raw.get("hidden_terminals", []), "route.hidden_terminals"
                    )
                ),
            )
        )
    annotations = tuple(
        (
            _expect_str(_expect_dict(item, "annotation").get("key"), "annotation.key"),
            _expect_str(
                _expect_dict(item, "annotation").get("value"), "annotation.value"
            ),
        )
        for item in _expect_list(root.get("annotations"), "annotations")
    )
    return SchematicState(
        problem=problem,
        stage=DrawingStage(_expect_str(root.get("stage"), "stage")),
        algorithm=_expect_str(root.get("algorithm"), "algorithm"),
        partitions=partitions,
        placements=placements,
        ports=ports,
        routes=tuple(routes),
        annotations=annotations,
        schema_version=schema_version,
    )


def state_digest(state: SchematicState) -> str:
    """Return a stable content digest for snapshot identity and deduplication."""

    payload = json.dumps(
        state_to_dict(state), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dump_state(state: SchematicState, path: Path) -> None:
    """Write a canonical, human-readable drawing state JSON file."""

    path.write_text(
        json.dumps(state_to_dict(state), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def load_state(path: Path) -> SchematicState:
    """Load a standalone state or a pipeline snapshot artifact.

    Snapshot envelopes written by :func:`write_pipeline_artifacts` include a
    content digest.  When present, that digest is verified before the state is
    returned so a stale or edited artifact cannot silently enter a later run.
    """

    data: object = json.loads(path.read_text(encoding="utf-8"))
    root = _expect_dict(data, "state document")
    if "state" not in root:
        return state_from_dict(root)

    state = state_from_dict(root["state"])
    if "snapshot_id" in root:
        expected_digest = _expect_str(root["snapshot_id"], "snapshot_id")
        actual_digest = state_digest(state)
        if expected_digest != actual_digest:
            raise ValueError(
                "snapshot digest mismatch: "
                f"expected {expected_digest}, computed {actual_digest}"
            )
    return state


def cost_report_to_dict(report: CostReport) -> dict[str, object]:
    """Convert a cost report to stable JSON data."""

    return {
        "stage": report.stage.value,
        "hard_violations": list(report.hard_violations),
        "total": report.total,
        "components": [
            {
                "name": component.name,
                "value": component.value,
                "weight": component.weight,
                "weighted_value": component.weighted_value,
                "evidence": component.evidence,
            }
            for component in report.components
        ],
    }


def quality_report_to_dict(report: QualityReport) -> dict[str, object]:
    """Convert a final quality report to stable JSON data."""

    return {
        "electrical_status": report.electrical_status,
        "score": report.score,
        "grade": report.grade,
        "confidence": report.confidence,
        "dimensions": [
            {"name": name, "score": score} for name, score in report.dimensions
        ],
        "hard_violations": list(report.hard_violations),
        "stage_reports": [cost_report_to_dict(item) for item in report.reports],
    }


def result_to_dict(result: PipelineResult) -> dict[str, object]:
    """Convert selected snapshots and quality into a compact run manifest."""

    parent_digest: str | None = None
    snapshots: list[dict[str, object]] = []
    for snapshot in result.snapshots:
        digest = state_digest(snapshot.state)
        snapshots.append(
            {
                "index": snapshot.index,
                "stage": snapshot.stage.value,
                "algorithm": snapshot.algorithm,
                "snapshot_id": digest,
                "parent_snapshot_id": parent_digest,
                "cost": cost_report_to_dict(snapshot.cost),
            }
        )
        parent_digest = digest
    return {
        "schema_version": SCHEMA_VERSION,
        "cell_name": result.final_state.problem.cell_name,
        "snapshots": snapshots,
        "candidate_failures": list(result.candidate_failures),
        "quality": quality_report_to_dict(result.quality),
    }


def _point_to_dict(point: GridPoint) -> dict[str, int]:
    return {"x": point.x, "y": point.y}


def _point_from_object(value: object, label: str) -> GridPoint:
    raw = _expect_dict(value, label)
    return GridPoint(
        x=_expect_int(raw.get("x"), f"{label}.x"),
        y=_expect_int(raw.get("y"), f"{label}.y"),
    )


def _expect_dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return {str(key): item for key, item in value.items()}


def _expect_list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return list(value)


def _expect_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _expect_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    return value


def _expect_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value

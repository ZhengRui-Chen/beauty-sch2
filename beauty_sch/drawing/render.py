"""SVG rendering and artifact export for every pipeline checkpoint."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from beauty_sch.cdl import NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    DrawingStage,
    GridBounds,
    GridPoint,
    PortSide,
    SchematicState,
    expand_path,
    route_pin_points,
    terminal_point,
)
from beauty_sch.drawing.pipeline import PipelineResult
from beauty_sch.drawing.serialization import (
    cost_report_to_dict,
    quality_report_to_dict,
    result_to_dict,
    state_digest,
    state_to_dict,
)
from beauty_sch.drawing.skins import IeeeSkin, SchematicSkin, SvgTransform, svg_id


@dataclass(frozen=True, slots=True)
class SvgRenderer:
    """Render the logical scene with a replaceable visual skin."""

    skin: SchematicSkin = IeeeSkin()
    scale: float | None = None
    margin: float | None = None

    def render(self, state: SchematicState, *, title: str | None = None) -> str:
        """Render any stage, including unplaced partition diagnostics."""

        if not state.placements:
            return self._render_partition_cards(state, title=title)
        return self._render_grid_state(state, title=title)

    def write(
        self, state: SchematicState, path: Path, *, title: str | None = None
    ) -> None:
        """Write an SVG using UTF-8."""

        path.write_text(self.render(state, title=title), encoding="utf-8")

    def _render_grid_state(self, state: SchematicState, *, title: str | None) -> str:
        raw_bounds = self._visible_bounds(state)
        if raw_bounds is None:
            raw_bounds = GridBounds(0, 0, 10, 10)
        padding = self.skin.metrics.bounds_padding
        bounds = GridBounds(
            raw_bounds.min_x - padding,
            raw_bounds.min_y - padding,
            raw_bounds.max_x + padding,
            raw_bounds.max_y + padding,
        )
        scale = self.scale if self.scale is not None else self.skin.metrics.grid_scale
        margin = self.margin if self.margin is not None else self.skin.metrics.margin
        header = self.skin.metrics.header_height
        width = max(scale, (bounds.max_x - bounds.min_x) * scale) + margin * 2
        height = max(scale, (bounds.max_y - bounds.min_y) * scale) + margin * 2 + header
        transform = SvgTransform(
            scale=scale,
            offset_x=margin - bounds.min_x * scale,
            offset_y=margin + header - bounds.min_y * scale,
        )
        elements = self._svg_start(width, height, state, title)
        if self.skin.show_grid:
            elements.extend(self._grid_lines(bounds, transform))
        if state.stage != DrawingStage.TIDY or self.skin.show_grid:
            elements.extend(self._partition_regions(state, transform))
        if state.stage == DrawingStage.PLACE:
            elements.extend(self._ratlines(state, transform))
        else:
            elements.extend(self._routes(state, transform))
        elements.extend(self._ports(state, transform))
        hidden_terminals = frozenset(
            terminal for route in state.routes for terminal in route.hidden_terminals
        )
        for placement in sorted(state.placements, key=lambda item: item.device):
            try:
                primitive = state.problem.primitive(placement.device)
            except KeyError:
                elements.extend(_unknown_device_marker(placement, transform))
            else:
                elements.extend(
                    self.skin.render_device(
                        primitive,
                        placement,
                        transform,
                        hidden_terminals=hidden_terminals,
                    )
                )
        elements.append("</svg>\n")
        return "\n".join(elements)

    def _visible_bounds(self, state: SchematicState) -> GridBounds | None:
        """Return geometric bounds without editor-style text gutters."""

        hidden = {
            terminal for route in state.routes for terminal in route.hidden_terminals
        }
        points: list[GridPoint] = []
        for placement in state.placements:
            try:
                primitive = state.problem.primitive(placement.device)
            except KeyError:
                points.append(placement.center)
                continue
            for pin in primitive.pins:
                if f"{primitive.name}.{pin.terminal}" in hidden:
                    continue
                points.append(terminal_point(primitive, placement, pin.terminal))
        for port in state.ports:
            if f"port:{port.net}" not in hidden:
                points.append(port.point)
                points.extend(_long_text_extent(port.point, port.net, port.side))
        for route in state.routes:
            for path in route.paths:
                points.extend(path.points)
            for label in route.labels:
                points.append(label.point)
                points.extend(
                    _long_text_extent(label.point, label.visible_text, label.side)
                )
            points.extend(route.junctions)
        if not points:
            return None
        return GridBounds(
            min(point.x for point in points),
            min(point.y for point in points),
            max(point.x for point in points),
            max(point.y for point in points),
        )

    def _render_partition_cards(
        self, state: SchematicState, *, title: str | None
    ) -> str:
        groups = state.partitions
        if not groups:
            from beauty_sch.drawing.ir import Partition

            groups = (
                Partition(
                    name="CDL primitives",
                    members=tuple(
                        primitive.name for primitive in state.problem.primitives
                    ),
                ),
            )
        card_width = 190.0
        gap = 24.0
        height = max(220.0, 110.0 + max(len(group.members) for group in groups) * 24)
        width = 48.0 + len(groups) * (card_width + gap)
        elements = self._svg_start(width, height, state, title)
        for index, group in enumerate(groups):
            x = 24.0 + index * (card_width + gap)
            color = self.skin.partition_color(index)
            elements.append(
                f'<rect class="partition" x="{x:.2f}" y="76" '
                f'width="{card_width:.2f}" height="{height - 100:.2f}" '
                f'stroke="{color}" fill="{color}" rx="8" />'
            )
            elements.append(
                f'<text class="title" x="{x + 14:.2f}" y="102">'
                f"{escape(group.name)}</text>"
            )
            for row, member in enumerate(group.members):
                try:
                    kind = state.problem.primitive(member).kind.value
                except KeyError:
                    kind = "UNKNOWN"
                elements.append(
                    f'<text class="device-label" x="{x + 16:.2f}" '
                    f'y="{130 + row * 23:.2f}">{escape(member)}  '
                    f"[{kind}]</text>"
                )
        elements.append("</svg>\n")
        return "\n".join(elements)

    def _svg_start(
        self,
        width: float,
        height: float,
        state: SchematicState,
        title: str | None,
    ) -> list[str]:
        resolved_title = title or state.problem.cell_name
        elements = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" '
            f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" '
            f'data-skin="{escape(self.skin.name)}" '
            f'data-stage="{state.stage.value}">',
            f"<style>{self.skin.stylesheet()}</style>",
            '<rect width="100%" height="100%" fill="white" />',
        ]
        if self.skin.metrics.show_metadata:
            elements.extend(
                (
                    f"<title>{escape(resolved_title)}</title>",
                    f'<text class="title" x="22" y="28">'
                    f"{escape(resolved_title)}</text>",
                    f'<text class="subtitle" x="22" y="47">stage: '
                    f"{state.stage.value} · algorithm: "
                    f"{escape(state.algorithm)}</text>",
                )
            )
        return elements

    def _grid_lines(self, bounds: GridBounds, transform: SvgTransform) -> list[str]:
        lines: list[str] = []
        for x in range(bounds.min_x, bounds.max_x + 1):
            top = transform.point(GridPoint(x, bounds.min_y))
            bottom = transform.point(GridPoint(x, bounds.max_y))
            lines.append(
                f'<line x1="{top[0]:.2f}" y1="{top[1]:.2f}" '
                f'x2="{bottom[0]:.2f}" y2="{bottom[1]:.2f}" '
                'stroke="#dfe4ec" stroke-width=".65" />'
            )
        for y in range(bounds.min_y, bounds.max_y + 1):
            left = transform.point(GridPoint(bounds.min_x, y))
            right = transform.point(GridPoint(bounds.max_x, y))
            lines.append(
                f'<line x1="{left[0]:.2f}" y1="{left[1]:.2f}" '
                f'x2="{right[0]:.2f}" y2="{right[1]:.2f}" '
                'stroke="#dfe4ec" stroke-width=".65" />'
            )
        return lines

    def _partition_regions(
        self, state: SchematicState, transform: SvgTransform
    ) -> list[str]:
        elements: list[str] = []
        for index, partition in enumerate(state.partitions):
            points = [
                state.placement(member).center
                for member in partition.members
                if any(item.device == member for item in state.placements)
            ]
            if not points:
                continue
            top_left = transform.point(
                GridPoint(
                    min(point.x for point in points) - 2,
                    min(point.y for point in points) - 2,
                )
            )
            bottom_right = transform.point(
                GridPoint(
                    max(point.x for point in points) + 2,
                    max(point.y for point in points) + 2,
                )
            )
            color = self.skin.partition_color(index)
            elements.append(
                f'<rect class="partition" x="{top_left[0]:.2f}" '
                f'y="{top_left[1]:.2f}" '
                f'width="{bottom_right[0] - top_left[0]:.2f}" '
                f'height="{bottom_right[1] - top_left[1]:.2f}" '
                f'stroke="{color}" fill="{color}" rx="8" />'
            )
            elements.append(
                f'<text class="partition-label" x="{top_left[0] + 6:.2f}" '
                f'y="{top_left[1] + 14:.2f}">{escape(partition.name)}</text>'
            )
        return elements

    def _ratlines(self, state: SchematicState, transform: SvgTransform) -> list[str]:
        elements: list[str] = []
        for net in state.problem.nets:
            points = tuple(
                dict.fromkeys(
                    point for _label, point in route_pin_points(state, net.name)
                )
            )
            if len(points) < 2:
                continue
            root_x, root_y = transform.point(points[0])
            for point in points[1:]:
                x, y = transform.point(point)
                elements.append(
                    f'<line class="ratline" x1="{root_x:.2f}" y1="{root_y:.2f}" '
                    f'x2="{x:.2f}" y2="{y:.2f}" data-net="{escape(net.name)}" />'
                )
        return elements

    def _routes(self, state: SchematicState, transform: SvgTransform) -> list[str]:
        elements: list[str] = []
        for route in state.routes:
            color = self.skin.wire_color(_net_role(state, route.net))
            for index, path in enumerate(route.paths):
                points = " ".join(
                    f"{x:.2f},{y:.2f}"
                    for x, y in (transform.point(p) for p in path.points)
                )
                elements.append(
                    f'<polyline id="route-{svg_id(route.net)}-{index}" '
                    f'class="wire" points="{points}" stroke="{color}" '
                    f'data-net="{escape(route.net)}" />'
                )

        crossovers = _crossovers(state)
        if crossovers and not getattr(self.skin, "allow_crossovers", True):
            points = ", ".join(str(crossing.point) for crossing in crossovers)
            raise ValueError(
                "publication rendering forbids different-net crossings at " + points
            )
        for crossing in crossovers:
            elements.extend(
                self.skin.render_crossover(
                    crossing.point,
                    crossing.horizontal_net,
                    _net_role(state, crossing.horizontal_net),
                    crossing.vertical_net,
                    _net_role(state, crossing.vertical_net),
                    transform,
                )
            )

        hidden_terminals = {
            terminal for route in state.routes for terminal in route.hidden_terminals
        }
        port_labels = {
            (port.point, port.net)
            for port in state.ports
            if f"port:{port.net}" not in hidden_terminals
        }
        for route in state.routes:
            for index, label in enumerate(route.labels):
                if (label.point, label.text) in port_labels:
                    continue
                elements.extend(
                    self.skin.render_net_label(
                        route.net,
                        index,
                        label,
                        _net_role(state, route.net),
                        transform,
                    )
                )

        for route in state.routes:
            for junction in route.junctions:
                elements.extend(
                    self.skin.render_junction(
                        route.net,
                        _net_role(state, route.net),
                        junction,
                        transform,
                    )
                )
        return elements

    def _ports(self, state: SchematicState, transform: SvgTransform) -> list[str]:
        elements: list[str] = []
        hidden_terminals = {
            terminal for route in state.routes for terminal in route.hidden_terminals
        }
        for port in state.ports:
            if f"port:{port.net}" in hidden_terminals:
                continue
            elements.extend(
                self.skin.render_port(
                    port,
                    _net_role(state, port.net),
                    transform,
                )
            )
        return elements


def _net_role(state: SchematicState, net: str) -> NetRole:
    """Return a safe diagnostic color role for possibly invalid plugin output."""

    try:
        return state.problem.net(net).role
    except KeyError:
        return NetRole.SIGNAL


def _long_text_extent(
    point: GridPoint,
    text: str,
    side: PortSide,
) -> tuple[GridPoint, ...]:
    """Reserve conservative grid width for every rendered label."""

    extent = max(1, math.ceil(len(text) * 0.32))
    if side == PortSide.LEFT:
        return (GridPoint(point.x - extent, point.y),)
    if side == PortSide.RIGHT:
        return (GridPoint(point.x + extent, point.y),)
    half_width = math.ceil(extent / 2)
    y = point.y - 1 if side == PortSide.TOP else point.y + 1
    return (
        GridPoint(point.x - half_width, y),
        GridPoint(point.x + half_width, y),
    )


def _unknown_device_marker(
    placement: DevicePlacement,
    transform: SvgTransform,
) -> tuple[str, ...]:
    """Render invalid extra placements without blocking artifact generation."""

    x, y = transform.point(placement.center)
    radius = transform.scale * 0.35
    return (
        f'<g id="unknown-device-{svg_id(placement.device)}" '
        'data-diagnostic="unknown-device">',
        f'<line x1="{x - radius:.2f}" y1="{y - radius:.2f}" '
        f'x2="{x + radius:.2f}" y2="{y + radius:.2f}" '
        'stroke="#d92d20" stroke-width="2.4" />',
        f'<line x1="{x - radius:.2f}" y1="{y + radius:.2f}" '
        f'x2="{x + radius:.2f}" y2="{y - radius:.2f}" '
        'stroke="#d92d20" stroke-width="2.4" />',
        f'<text class="device-label" x="{x + radius + 4:.2f}" y="{y:.2f}" '
        f'fill="#d92d20">{escape(placement.device)}?</text>',
        "</g>",
    )


@dataclass(frozen=True, slots=True)
class _Crossover:
    """One different-net X crossing rendered with a jump bridge."""

    point: GridPoint
    horizontal_net: str
    vertical_net: str


def _crossovers(state: SchematicState) -> tuple[_Crossover, ...]:
    """Find deterministic straight-through X crossings between different nets."""

    neighbors: dict[str, dict[GridPoint, set[GridPoint]]] = {}
    for route in state.routes:
        net_neighbors = neighbors.setdefault(route.net, {})
        for path in route.paths:
            try:
                edges = expand_path(path)
            except ValueError:
                continue
            for first, second in edges:
                net_neighbors.setdefault(first, set()).add(second)
                net_neighbors.setdefault(second, set()).add(first)

    axes: dict[str, dict[GridPoint, str]] = {}
    for net, points in neighbors.items():
        axes[net] = {}
        for point, adjacent in points.items():
            if len(adjacent) != 2:
                continue
            if (
                GridPoint(point.x - 1, point.y) in adjacent
                and GridPoint(point.x + 1, point.y) in adjacent
            ):
                axes[net][point] = "horizontal"
            elif (
                GridPoint(point.x, point.y - 1) in adjacent
                and GridPoint(point.x, point.y + 1) in adjacent
            ):
                axes[net][point] = "vertical"

    crossings: set[_Crossover] = set()
    nets = sorted(axes)
    for first_index, first_net in enumerate(nets):
        for second_net in nets[first_index + 1 :]:
            common = set(axes[first_net]) & set(axes[second_net])
            for point in common:
                first_axis = axes[first_net][point]
                second_axis = axes[second_net][point]
                if first_axis == "horizontal" and second_axis == "vertical":
                    crossings.add(_Crossover(point, first_net, second_net))
                elif first_axis == "vertical" and second_axis == "horizontal":
                    crossings.add(_Crossover(point, second_net, first_net))
    return tuple(
        sorted(
            crossings,
            key=lambda item: (
                item.point.y,
                item.point.x,
                item.horizontal_net,
                item.vertical_net,
            ),
        )
    )


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Paths written for a complete observable pipeline run."""

    root: Path
    files: tuple[Path, ...]


def write_pipeline_artifacts(
    result: PipelineResult,
    directory: Path,
    *,
    skin: SchematicSkin | None = None,
) -> ArtifactManifest:
    """Write canonical JSON, SVG for every stage, and final quality evidence."""

    directory.mkdir(parents=True, exist_ok=True)
    renderer = SvgRenderer(skin=skin or IeeeSkin())
    files: list[Path] = []
    parent_id: str | None = None
    for snapshot in result.snapshots:
        stem = f"{snapshot.index:02d}-{snapshot.stage.value}"
        digest = state_digest(snapshot.state)
        payload: dict[str, object] = {
            "snapshot_id": digest,
            "parent_snapshot_id": parent_id,
            "stage": snapshot.stage.value,
            "algorithm": snapshot.algorithm,
            "state": state_to_dict(snapshot.state),
            "cost": cost_report_to_dict(snapshot.cost),
        }
        json_path = directory / f"{stem}.json"
        svg_path = directory / f"{stem}.svg"
        json_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        renderer.write(
            snapshot.state,
            svg_path,
            title=f"{snapshot.state.problem.cell_name} · {snapshot.stage.value}",
        )
        files.extend((json_path, svg_path))
        parent_id = digest

    quality_path = directory / "quality.json"
    quality_path.write_text(
        json.dumps(
            quality_report_to_dict(result.quality),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    run_path = directory / "run.json"
    run_path.write_text(
        json.dumps(result_to_dict(result), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    final_path = directory / "final.svg"
    renderer.write(result.final_state, final_path)
    files.extend((quality_path, run_path, final_path))
    return ArtifactManifest(root=directory, files=tuple(files))

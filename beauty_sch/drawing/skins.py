"""Replaceable SVG skins for fixed schematic grid geometry."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from html import escape
from typing import Protocol

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    GridPoint,
    NetLabel,
    PortPlacement,
    PortSide,
    Primitive,
    terminal_point,
)


@dataclass(frozen=True, slots=True)
class SvgTransform:
    """Map logical grid coordinates into SVG user-space coordinates."""

    scale: float
    offset_x: float
    offset_y: float

    def point(self, point: GridPoint) -> tuple[float, float]:
        """Transform one logical grid point."""

        return (
            self.offset_x + point.x * self.scale,
            self.offset_y + point.y * self.scale,
        )


@dataclass(frozen=True, slots=True)
class SkinMetrics:
    """Canvas metrics owned by a visual skin.

    Keeping these values beside the symbol style lets a publication skin use a
    compact canvas while a diagnostic skin reserves room for its header and
    grid.  They never affect logical grid coordinates or terminal anchors.
    """

    grid_scale: float
    margin: float
    bounds_padding: int
    header_height: float
    show_metadata: bool


class SchematicSkin(Protocol):
    """Visual-only plugin; it must not alter footprint or pin anchors."""

    name: str
    show_grid: bool
    allow_crossovers: bool
    metrics: SkinMetrics

    def stylesheet(self) -> str:
        """Return CSS embedded in the SVG."""

    def wire_color(self, role: NetRole) -> str:
        """Return a wire color for a net role."""

    def partition_color(self, index: int) -> str:
        """Return a stable diagnostic color for a partition."""

    def render_device(
        self,
        primitive: Primitive,
        placement: DevicePlacement,
        transform: SvgTransform,
        *,
        hidden_terminals: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Render one primitive while preserving fixed anchors."""

    def render_crossover(
        self,
        point: GridPoint,
        horizontal_net: str,
        horizontal_role: NetRole,
        vertical_net: str,
        vertical_role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render one explicit different-net jump crossing."""

    def render_junction(
        self,
        net: str,
        role: NetRole,
        point: GridPoint,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render one same-net electrical junction."""

    def render_net_label(
        self,
        net: str,
        index: int,
        label: NetLabel,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render one directional label attached to a net."""

    def render_port(
        self,
        port: PortPlacement,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render one visible schematic port."""


class IeeeSkin:
    """Black-and-white publication skin for IC design figures.

    The symbols intentionally follow the restrained visual language commonly
    used in IEEE IC papers: thin black strokes, conventional supply symbols,
    Helvetica-compatible 9 pt labels, and no diagnostic decoration.  MOS
    symbols use the double-line gate/channel and source-arrow grammar common
    in transistor-level IC figures.
    """

    name = "ieee"
    allow_crossovers = True
    show_grid = False
    show_device_names = False
    metrics = SkinMetrics(
        grid_scale=24.0,
        margin=18.0,
        bounds_padding=0,
        header_height=0.0,
        show_metadata=False,
    )

    def stylesheet(self) -> str:
        """Return the publication skin's embedded CSS."""

        return """
        .device-line { stroke: #111; stroke-width: 1.2; fill: none;
                       stroke-linecap: square; stroke-linejoin: miter; }
        .device-arrow { stroke: #111; stroke-width: .8; fill: #111;
                        stroke-linejoin: miter; }
        .device-label, .port-label, .net-label, .partition-label,
        .partition-card-title {
            font-family: Arial, Helvetica, sans-serif;
            font-size: 9pt;
            font-weight: 400;
            fill: #111;
        }
        .net-label-stub { stroke-width: 1.2; }
        .wire { fill: none; stroke-width: 1.2; stroke-linecap: square;
                stroke-linejoin: miter; }
        .crossover-mask { stroke: white; stroke-width: 4.2;
                          stroke-linecap: butt; }
        .crossover { fill: none; stroke-width: 1.2; stroke-linecap: square; }
        .ratline { fill: none; stroke: #888; stroke-width: .8;
                   stroke-dasharray: 3 3; }
        .junction { stroke: none; }
        .partition { stroke-width: .8; stroke-dasharray: 4 3; fill-opacity: .025; }
        .title { font: 600 9pt Arial, Helvetica, sans-serif; fill: #111; }
        .subtitle { font: 9pt Arial, Helvetica, sans-serif; fill: #555; }
        """

    def wire_color(self, role: NetRole) -> str:
        """Return black for every net role in a publication figure."""

        del role
        return "#111"

    def partition_color(self, index: int) -> str:
        """Return a stable monochrome diagnostic partition color."""

        del index
        return "#777"

    def render_device(
        self,
        primitive: Primitive,
        placement: DevicePlacement,
        transform: SvgTransform,
        *,
        hidden_terminals: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Render a reference-style transistor or diode at fixed anchors."""

        if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}:
            return self._render_mos(
                primitive,
                placement,
                transform,
                hidden_terminals=hidden_terminals,
            )
        return self._render_diode(
            primitive,
            placement,
            transform,
            hidden_terminals=hidden_terminals,
        )

    def render_crossover(
        self,
        point: GridPoint,
        horizontal_net: str,
        horizontal_role: NetRole,
        vertical_net: str,
        vertical_role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Leave a clean crossing as two plain wires without an overlay."""

        del point, horizontal_net, horizontal_role, vertical_net, vertical_role
        del transform
        return ()

    def render_junction(
        self,
        net: str,
        role: NetRole,
        point: GridPoint,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render a filled same-net connection dot."""

        x, y = transform.point(point)
        color = self.wire_color(role)
        return (
            f'<circle class="junction" cx="{x:.2f}" cy="{y:.2f}" '
            f'r="2.0" fill="{color}" data-net="{escape(net)}" '
            'data-symbol-part="junction-dot" '
            'data-connection="junction" />',
        )

    def render_net_label(
        self,
        net: str,
        index: int,
        label: NetLabel,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render a net label without implying a junction dot."""

        if role in {NetRole.POWER, NetRole.GROUND}:
            elements = list(
                self.render_port(
                    PortPlacement(
                        net=label.text,
                        point=label.point,
                        side=(
                            PortSide.TOP if role == NetRole.POWER else PortSide.BOTTOM
                        ),
                    ),
                    role,
                    transform,
                )
            )
            elements[0] = elements[0].replace(
                f'id="port-{svg_id(label.text)}"',
                f'id="label-{svg_id(net)}-{index}" class="local-supply-label" '
                f'data-net="{escape(net)}" data-label="{escape(label.text)}"',
            )
            if role == NetRole.GROUND:
                elements = [element for element in elements if "<text " not in element]
            return tuple(elements)

        x, y = transform.point(label.point)
        directions = {
            PortSide.LEFT: (-1.0, 0.0),
            PortSide.RIGHT: (1.0, 0.0),
            PortSide.TOP: (0.0, -1.0),
            PortSide.BOTTOM: (0.0, 1.0),
        }
        dx, dy = directions[label.side]
        stub = transform.scale * 0.22
        end_x = x + dx * stub
        end_y = y + dy * stub
        text_x = end_x + dx * 3.5
        text_y = end_y + (
            3.5 if label.side in {PortSide.LEFT, PortSide.RIGHT} else dy * 3.0
        )
        anchor = "middle"
        if label.side == PortSide.LEFT:
            anchor = "end"
        elif label.side == PortSide.RIGHT:
            anchor = "start"
        color = self.wire_color(role)
        return (
            f'<g id="label-{svg_id(net)}-{index}" class="net-label-group" '
            f'data-net="{escape(net)}" data-label="{escape(label.text)}">',
            f'<line class="net-label-stub" x1="{x:.2f}" y1="{y:.2f}" '
            f'x2="{end_x:.2f}" y2="{end_y:.2f}" stroke="{color}" '
            'data-symbol-part="label-stub" />',
            f'<text class="net-label" x="{text_x:.2f}" y="{text_y:.2f}" '
            f'text-anchor="{anchor}" fill="{color}" '
            f'data-symbol-part="label-text">{escape(label.text)}</text>',
            "</g>",
        )

    def render_port(
        self,
        port: PortPlacement,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render a conventional signal, power, or ground port."""

        x, y = transform.point(port.point)
        color = self.wire_color(role)
        kind = role.value.lower()
        if role == NetRole.POWER:
            stem = transform.scale * 0.25
            wing = transform.scale * 0.12
            return (
                f'<g id="port-{svg_id(port.net)}" data-port-kind="{kind}">',
                f'<line class="device-line" x1="{x:.2f}" y1="{y:.2f}" '
                f'x2="{x:.2f}" y2="{y - stem:.2f}" '
                'data-symbol-part="supply-stem" />',
                f'<path d="M {x - wing:.2f} {y - stem + wing:.2f} '
                f"L {x:.2f} {y - stem:.2f} "
                f'L {x + wing:.2f} {y - stem + wing:.2f}" '
                f'class="device-line" data-symbol-part="supply-arrow" />',
                f'<text class="port-label" x="{x:.2f}" '
                f'y="{y - stem - 3.0:.2f}" text-anchor="middle">'
                f"{escape(port.net)}</text>",
                "</g>",
            )
        if role == NetRole.GROUND:
            stem = transform.scale * 0.24
            bar_y = y + stem
            widths = (
                transform.scale * 0.27,
                transform.scale * 0.18,
                transform.scale * 0.09,
            )
            elements = [
                f'<g id="port-{svg_id(port.net)}" data-port-kind="{kind}">',
                f'<line class="device-line" x1="{x:.2f}" y1="{y:.2f}" '
                f'x2="{x:.2f}" y2="{bar_y:.2f}" '
                'data-symbol-part="ground-stem" />',
            ]
            for index, half_width in enumerate(widths):
                current_y = bar_y + index * 3.2
                elements.append(
                    f'<line class="device-line" x1="{x - half_width:.2f}" '
                    f'y1="{current_y:.2f}" x2="{x + half_width:.2f}" '
                    f'y2="{current_y:.2f}" data-symbol-part="ground-bar" />'
                )
            elements.extend(
                (
                    f'<text class="port-label" x="{x + widths[0] + 4.0:.2f}" '
                    f'y="{bar_y + 3.5:.2f}" text-anchor="start">'
                    f"{escape(port.net)}</text>",
                    "</g>",
                )
            )
            return tuple(elements)

        label_offsets = {
            PortSide.LEFT: (-4.0, 3.5, "end"),
            PortSide.RIGHT: (4.0, 3.5, "start"),
            PortSide.TOP: (0.0, -4.0, "middle"),
            PortSide.BOTTOM: (0.0, 11.0, "middle"),
        }
        dx, dy, anchor = label_offsets[port.side]
        direction = {
            PortSide.LEFT: (-1.0, 0.0),
            PortSide.RIGHT: (1.0, 0.0),
            PortSide.TOP: (0.0, -1.0),
            PortSide.BOTTOM: (0.0, 1.0),
        }[port.side]
        stub = transform.scale * 0.18
        end_x = x + direction[0] * stub
        end_y = y + direction[1] * stub
        return (
            f'<g id="port-{svg_id(port.net)}" data-port-kind="{kind}" '
            f'data-net="{escape(port.net)}">',
            f'<line class="device-line" x1="{x:.2f}" y1="{y:.2f}" '
            f'x2="{end_x:.2f}" y2="{end_y:.2f}" '
            'data-symbol-part="signal-pin" />',
            f'<text class="port-label" x="{end_x + dx:.2f}" '
            f'y="{end_y + dy:.2f}" '
            f'text-anchor="{anchor}" fill="{color}" '
            f'data-symbol-part="port-label">{escape(port.net)}</text>',
            "</g>",
        )

    def _render_mos(
        self,
        primitive: Primitive,
        placement: DevicePlacement,
        transform: SvgTransform,
        *,
        hidden_terminals: frozenset[str],
    ) -> tuple[str, ...]:
        """Render the double-line MOS symbol used in transistor-level papers."""

        center_x, center_y = transform.point(placement.center)
        drain_x, drain_y = transform.point(terminal_point(primitive, placement, "d"))
        source_x, source_y = transform.point(terminal_point(primitive, placement, "s"))
        gate_x, gate_y = transform.point(terminal_point(primitive, placement, "g"))
        body_x, body_y = transform.point(terminal_point(primitive, placement, "b"))
        half_channel = transform.scale * 0.40
        channel_dx, channel_dy = _unit_vector(center_x, center_y, drain_x, drain_y)
        gate_dx, gate_dy = _unit_vector(center_x, center_y, gate_x, gate_y)
        body_dx, body_dy = _unit_vector(center_x, center_y, body_x, body_y)
        channel_center = (
            center_x + gate_dx * transform.scale * 0.44,
            center_y + gate_dy * transform.scale * 0.44,
        )
        drain_channel = (
            channel_center[0] + channel_dx * half_channel,
            channel_center[1] + channel_dy * half_channel,
        )
        source_channel = (
            channel_center[0] - channel_dx * half_channel,
            channel_center[1] - channel_dy * half_channel,
        )
        drain_bend = (
            center_x + channel_dx * half_channel,
            center_y + channel_dy * half_channel,
        )
        source_bend = (
            center_x - channel_dx * half_channel,
            center_y - channel_dy * half_channel,
        )
        gate_center = (
            center_x + gate_dx * transform.scale * 0.72,
            center_y + gate_dy * transform.scale * 0.72,
        )
        gate_half = transform.scale * 0.44
        gate_first = (
            gate_center[0] + channel_dx * gate_half,
            gate_center[1] + channel_dy * gate_half,
        )
        gate_second = (
            gate_center[0] - channel_dx * gate_half,
            gate_center[1] - channel_dy * gate_half,
        )
        body_plate_center = (
            center_x + body_dx * transform.scale * 0.24,
            center_y + body_dy * transform.scale * 0.24,
        )
        body_plate_half = transform.scale * 0.16
        body_plate_first = (
            body_plate_center[0] + channel_dx * body_plate_half,
            body_plate_center[1] + channel_dy * body_plate_half,
        )
        body_plate_second = body_plate_center
        terminal_ids = {
            terminal: f"{primitive.name}.{terminal}"
            for terminal in ("d", "g", "s", "b")
        }
        elements = [
            f'<g id="device-{svg_id(primitive.name)}" '
            f'data-kind="{primitive.kind.value}" '
            f'data-orientation="{placement.orientation.value}">',
            _line(*drain_channel, *source_channel, part="channel"),
            _line(*gate_first, *gate_second, part="gate"),
            _source_arrow(
                source_channel,
                source_bend,
                (channel_dx, channel_dy),
                primitive.kind,
                transform.scale,
            ),
        ]
        if terminal_ids["d"] not in hidden_terminals:
            elements.append(
                _terminal_polyline(
                    ((drain_x, drain_y), drain_bend, drain_channel),
                    terminal_ids["d"],
                    part="drain-lead",
                )
            )
        if terminal_ids["s"] not in hidden_terminals:
            elements.append(
                _terminal_polyline(
                    ((source_x, source_y), source_bend, source_channel),
                    terminal_ids["s"],
                    part="source-lead",
                )
            )
        if terminal_ids["g"] not in hidden_terminals:
            elements.append(
                _terminal_line(
                    gate_x,
                    gate_y,
                    *gate_center,
                    terminal_ids["g"],
                    part="gate-lead",
                )
            )
        if terminal_ids["b"] not in hidden_terminals:
            elements.extend(
                (
                    _line(
                        *body_plate_first,
                        *body_plate_second,
                        part="body-plate",
                    ),
                    _terminal_line(
                        *body_plate_center,
                        body_x,
                        body_y,
                        terminal_ids["b"],
                        part="body-lead",
                    ),
                    _body_marker(
                        body_plate_center,
                        (body_x, body_y),
                        (channel_dx, channel_dy),
                        primitive.kind,
                        transform.scale,
                    ),
                )
            )
        if self.show_device_names:
            elements.append(
                f'<text class="device-label" x="{center_x + 6:.2f}" '
                f'y="{center_y - 6:.2f}">{escape(primitive.name)}</text>'
            )
        elements.append("</g>")
        return tuple(elements)

    def _render_diode(
        self,
        primitive: Primitive,
        placement: DevicePlacement,
        transform: SvgTransform,
        *,
        hidden_terminals: frozenset[str],
    ) -> tuple[str, ...]:
        center_x, center_y = transform.point(placement.center)
        anode_x, anode_y = transform.point(terminal_point(primitive, placement, "a"))
        cathode_x, cathode_y = transform.point(
            terminal_point(primitive, placement, "c")
        )
        size = transform.scale * 0.26
        axis_x, axis_y = _unit_vector(center_x, center_y, cathode_x, cathode_y)
        perpendicular_x, perpendicular_y = -axis_y, axis_x
        base = (center_x - axis_x * size, center_y - axis_y * size)
        tip = (center_x + axis_x * size, center_y + axis_y * size)
        first = (
            base[0] + perpendicular_x * size,
            base[1] + perpendicular_y * size,
        )
        second = (
            base[0] - perpendicular_x * size,
            base[1] - perpendicular_y * size,
        )
        bar_first = (
            tip[0] + perpendicular_x * size,
            tip[1] + perpendicular_y * size,
        )
        bar_second = (
            tip[0] - perpendicular_x * size,
            tip[1] - perpendicular_y * size,
        )
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (first, second, tip))
        elements = [
            f'<g id="device-{svg_id(primitive.name)}" data-kind="DIODE" '
            f'data-orientation="{placement.orientation.value}">',
        ]
        if f"{primitive.name}.a" not in hidden_terminals:
            elements.append(
                _terminal_line(
                    anode_x,
                    anode_y,
                    *base,
                    f"{primitive.name}.a",
                    part="anode-lead",
                )
            )
        elements.extend(
            (
                f'<polygon class="device-line" points="{points}" '
                'data-symbol-part="diode-body" />',
                _line(*bar_first, *bar_second, part="cathode-bar"),
            )
        )
        if f"{primitive.name}.c" not in hidden_terminals:
            elements.append(
                _terminal_line(
                    *tip,
                    cathode_x,
                    cathode_y,
                    f"{primitive.name}.c",
                    part="cathode-lead",
                )
            )
        if self.show_device_names:
            elements.append(
                f'<text class="device-label" x="{center_x + 6:.2f}" '
                f'y="{center_y - 8:.2f}">{escape(primitive.name)}</text>'
            )
        elements.append("</g>")
        return tuple(elements)


class ClassicSkin(IeeeSkin):
    """Compatibility name for the publication symbol set."""

    name = "classic"


class DebugSkin(ClassicSkin):
    """Classic symbols with a visible grid and pin-anchor labels."""

    name = "debug"
    show_grid = True
    allow_crossovers = True
    show_device_names = True
    metrics = SkinMetrics(
        grid_scale=34.0,
        margin=54.0,
        bounds_padding=2,
        header_height=34.0,
        show_metadata=True,
    )

    def stylesheet(self) -> str:
        """Return the publication CSS plus explicit diagnostic decoration."""

        return (
            super().stylesheet()
            + """
        .device-line { stroke: #172033; stroke-width: 2; }
        .device-arrow { stroke: #172033; stroke-width: 1.2; fill: #172033; }
        .device-label { font-family: ui-monospace, monospace; font-size: 8pt;
                        fill: #172033; }
        .net-label, .port-label { font-size: 8pt; }
        .wire { stroke-width: 2; stroke-linejoin: round; }
        .net-label-stub { stroke-width: 2; }
        .crossover { stroke-width: 2; }
        .crossover-mask { stroke-width: 6; }
        .partition { stroke-width: 1.2; stroke-dasharray: 6 4;
                     fill-opacity: .055; }
        .partition-label { fill: #687086; }
        .title { font: 600 11pt Arial, Helvetica, sans-serif; fill: #172033; }
        .subtitle { font: 8pt Arial, Helvetica, sans-serif; fill: #687086; }
        """
        )

    def wire_color(self, role: NetRole) -> str:
        """Return role colors that make routing diagnostics obvious."""

        if role == NetRole.POWER:
            return "#c33f4a"
        if role == NetRole.GROUND:
            return "#48566f"
        return "#2a62b8"

    def partition_color(self, index: int) -> str:
        """Return a stable diagnostic partition color."""

        colors = ("#7a5af8", "#0e9384", "#dd6b20", "#c11574", "#2e90fa")
        return colors[index % len(colors)]

    def render_crossover(
        self,
        point: GridPoint,
        horizontal_net: str,
        horizontal_role: NetRole,
        vertical_net: str,
        vertical_role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        """Render an explicit white-gap crossing in diagnostic output only."""

        x, y = transform.point(point)
        radius = transform.scale * 0.16
        horizontal_color = self.wire_color(horizontal_role)
        del vertical_role
        return (
            f'<line class="crossover-mask" x1="{x:.2f}" '
            f'y1="{y - radius:.2f}" x2="{x:.2f}" '
            f'y2="{y + radius:.2f}" data-symbol-part="crossing-gap" />',
            f'<line class="crossover" x1="{x - radius:.2f}" '
            f'y1="{y:.2f}" x2="{x + radius:.2f}" y2="{y:.2f}" '
            f'stroke="{horizontal_color}" '
            f'data-net="{escape(horizontal_net)}" '
            'data-crossing="jump" '
            f'data-over-net="{escape(vertical_net)}" />',
        )

    def render_device(
        self,
        primitive: Primitive,
        placement: DevicePlacement,
        transform: SvgTransform,
        *,
        hidden_terminals: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Render the symbol plus each electrical terminal anchor."""

        elements = list(
            super().render_device(
                primitive,
                placement,
                transform,
                hidden_terminals=hidden_terminals,
            )
        )
        elements.pop()
        for pin in primitive.pins:
            if f"{primitive.name}.{pin.terminal}" in hidden_terminals:
                continue
            x, y = transform.point(terminal_point(primitive, placement, pin.terminal))
            elements.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" '
                'fill="#f79009" opacity=".8" />'
            )
            elements.append(
                f'<text class="net-label" x="{x + 4:.2f}" y="{y - 4:.2f}">'
                f"{escape(pin.terminal)}:{escape(pin.net)}</text>"
            )
        elements.append("</g>")
        return tuple(elements)


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    part: str | None = None,
) -> str:
    """Render one symbol line with optional machine-readable semantics."""

    line = (
        f'<line class="device-line" x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}"'
    )
    if part is not None:
        line += f' data-symbol-part="{escape(part)}"'
    return line + " />"


def _terminal_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    terminal_id: str,
    *,
    part: str,
) -> str:
    """Render a device lead tagged with its stable terminal identifier."""

    line = _line(x1, y1, x2, y2, part=part)
    return line.removesuffix(" />") + f' data-terminal="{escape(terminal_id)}" />'


def _terminal_polyline(
    points: tuple[tuple[float, float], ...],
    terminal_id: str,
    *,
    part: str,
) -> str:
    """Render a tagged orthogonal device lead through one or more bends."""

    encoded_points = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline class="device-line" points="{encoded_points}" '
        f'data-symbol-part="{escape(part)}" '
        f'data-terminal="{escape(terminal_id)}" />'
    )


def _source_arrow(
    channel_point: tuple[float, float],
    bend_point: tuple[float, float],
    channel_axis: tuple[float, float],
    kind: DeviceKind,
    scale: float,
) -> str:
    """Render the source arrow that visually distinguishes PMOS and NMOS."""

    channel_dx, channel_dy = channel_axis
    link_dx, link_dy = _unit_vector(*channel_point, *bend_point)
    direction = -1.0 if kind == DeviceKind.PMOS else 1.0
    arrow_dx = link_dx * direction
    arrow_dy = link_dy * direction
    center = (
        (channel_point[0] + bend_point[0]) / 2.0,
        (channel_point[1] + bend_point[1]) / 2.0,
    )
    half_length = scale * 0.12
    half_width = scale * 0.10
    tip = (
        center[0] + arrow_dx * half_length,
        center[1] + arrow_dy * half_length,
    )
    base = (
        center[0] - arrow_dx * half_length,
        center[1] - arrow_dy * half_length,
    )
    first = (
        base[0] + channel_dx * half_width,
        base[1] + channel_dy * half_width,
    )
    second = (
        base[0] - channel_dx * half_width,
        base[1] - channel_dy * half_width,
    )
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (first, second, tip))
    arrow_direction = (
        "toward-channel" if kind == DeviceKind.PMOS else "away-from-channel"
    )
    return (
        f'<polygon class="device-arrow" points="{points}" '
        'data-symbol-part="source-arrow" '
        f'data-arrow-direction="{arrow_direction}" />'
    )


def _body_marker(
    start: tuple[float, float],
    end: tuple[float, float],
    channel_axis: tuple[float, float],
    kind: DeviceKind,
    scale: float,
) -> str:
    """Render a restrained body arrow without moving the bulk anchor."""

    body_dx, body_dy = _unit_vector(*start, *end)
    channel_dx, channel_dy = channel_axis
    direction = -1.0 if kind == DeviceKind.PMOS else 1.0
    tip_distance = scale * 0.19
    tip = (
        start[0] + body_dx * tip_distance,
        start[1] + body_dy * tip_distance,
    )
    base = (
        tip[0] - body_dx * direction * scale * 0.12,
        tip[1] - body_dy * direction * scale * 0.12,
    )
    half_width = scale * 0.07
    first = (
        base[0] + channel_dx * half_width,
        base[1] + channel_dy * half_width,
    )
    second = (
        base[0] - channel_dx * half_width,
        base[1] - channel_dy * half_width,
    )
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (first, second, tip))
    return (
        f'<polyline class="device-line" points="{points}" '
        'data-symbol-part="body-marker" />'
    )


def _unit_vector(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
) -> tuple[float, float]:
    """Return the cardinal unit vector from start to end."""

    dx = end_x - start_x
    dy = end_y - start_y
    length = abs(dx) + abs(dy)
    if length == 0:
        raise ValueError("symbol anchor must differ from its center")
    return dx / length, dy / length


def svg_id(text: str) -> str:
    """Encode arbitrary text as a stable, collision-free SVG identifier part.

    URL-safe base64 preserves the exact UTF-8 byte sequence, unlike lossy
    punctuation replacement where, for example, ``A-B`` and ``A_B`` collide.
    The leading ``x-`` also makes the result safe where an XML identifier must
    not start with a digit.
    """

    encoded = base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")
    return f"x-{encoded.rstrip('=')}"

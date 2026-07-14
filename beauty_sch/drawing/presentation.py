"""Shared text geometry and collision checks for publication schematics.

The renderer, tidy algorithm, and aesthetic evaluator use the same logical
geometry here.  This prevents a drawing from looking overlapped while its
cost model incorrectly reports zero conflicts.
"""

from __future__ import annotations

from dataclasses import dataclass

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    GridPoint,
    NetLabel,
    PortPlacement,
    PortSide,
    Primitive,
    SchematicState,
    terminal_point,
)

FONT_ASCENT = 0.375
FONT_DESCENT = 0.125
HORIZONTAL_BASELINE_OFFSET = 3.5 / 24.0
HORIZONTAL_TEXT_GAP = 3.5 / 24.0
VERTICAL_TEXT_GAP = 3.0 / 24.0
NET_LABEL_STUB = 0.22
PORT_LABEL_STUB = 0.18
TEXT_PADDING = 1.0 / 24.0


@dataclass(frozen=True, slots=True)
class PresentationRect:
    """Axis-aligned rectangle in logical grid coordinates."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def overlaps(self, other: PresentationRect) -> bool:
        """Return whether two rectangles have positive overlap area."""

        return not (
            self.max_x <= other.min_x
            or other.max_x <= self.min_x
            or self.max_y <= other.min_y
            or other.max_y <= self.min_y
        )


@dataclass(frozen=True, slots=True)
class TextLayout:
    """Rendered stub, baseline, alignment, and conservative glyph bounds."""

    stub_start: tuple[float, float]
    stub_end: tuple[float, float]
    text_x: float
    text_y: float
    text_anchor: str
    bounds: PresentationRect


@dataclass(frozen=True, slots=True)
class PresentationConflictReport:
    """Categorized text collisions in one rendered publication scene."""

    text_items: int
    text_text: int
    text_symbol: int
    text_wire: int
    text_stub: int
    details: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        """Return the total number of distinct text/graphics conflicts."""

        return self.text_text + self.text_symbol + self.text_wire + self.text_stub

    @property
    def selection_key(self) -> tuple[int, int, int, int, int]:
        """Return a deterministic tidy-stage minimization key."""

        return (
            self.total,
            self.text_symbol,
            self.text_text,
            self.text_wire,
            self.text_stub,
        )

    @property
    def evidence(self) -> str:
        """Return stable human-readable category counts."""

        return (
            f"text-text={self.text_text}, text-symbol={self.text_symbol}, "
            f"text-wire={self.text_wire}, text-stub={self.text_stub}"
        )


@dataclass(frozen=True, slots=True)
class _TextItem:
    key: str
    layout: TextLayout


@dataclass(frozen=True, slots=True)
class _Segment:
    key: str
    start: tuple[float, float]
    end: tuple[float, float]


def net_label_layout(label: NetLabel) -> TextLayout:
    """Return canonical IEEE geometry for one signal-net label."""

    return _directional_text_layout(
        point=label.point,
        text=label.visible_text,
        side=label.side,
        stub_length=NET_LABEL_STUB,
        horizontal_gap=HORIZONTAL_TEXT_GAP,
    )


def port_text_layout(port: PortPlacement, role: NetRole) -> TextLayout:
    """Return canonical IEEE geometry for one visible port label."""

    if role == NetRole.POWER:
        return _directional_text_layout(
            point=port.point,
            text=port.net,
            side=PortSide.TOP,
            stub_length=0.25,
            horizontal_gap=HORIZONTAL_TEXT_GAP,
        )
    if role == NetRole.GROUND:
        point_x = float(port.point.x)
        point_y = float(port.point.y)
        stem_end_y = point_y + 0.24
        text_x = point_x + 0.27 + 4.0 / 24.0
        text_y = stem_end_y + HORIZONTAL_BASELINE_OFFSET
        width = _text_width(port.net)
        return TextLayout(
            stub_start=(point_x, point_y),
            stub_end=(point_x, stem_end_y),
            text_x=text_x,
            text_y=text_y,
            text_anchor="start",
            bounds=_padded_rect(
                text_x,
                text_y - FONT_ASCENT,
                text_x + width,
                text_y + FONT_DESCENT,
            ),
        )
    return _directional_text_layout(
        point=port.point,
        text=port.net,
        side=port.side,
        stub_length=PORT_LABEL_STUB,
        horizontal_gap=4.0 / 24.0,
    )


def presentation_conflicts(state: SchematicState) -> PresentationConflictReport:
    """Detect text overlap with text, symbols, wires, and presentation stubs."""

    texts, stubs = _visible_text_items(state)
    text_text_pairs: set[tuple[str, str]] = set()
    text_symbol_pairs: set[tuple[str, str]] = set()
    text_wire_pairs: set[tuple[str, str]] = set()
    text_stub_pairs: set[tuple[str, str]] = set()
    details: set[str] = set()

    for index, left in enumerate(texts):
        for right in texts[index + 1 :]:
            if not left.layout.bounds.overlaps(right.layout.bounds):
                continue
            ordered = sorted((left.key, right.key))
            pair = (ordered[0], ordered[1])
            text_text_pairs.add(pair)
            details.add(f"text-text:{pair[0]}:{pair[1]}")

    symbol_segments, symbol_rects = _symbol_geometry(state)
    wire_segments = _wire_segments(state)
    for text in texts:
        for symbol_key, rect in symbol_rects:
            if not text.layout.bounds.overlaps(rect):
                continue
            text_symbol_pairs.add((text.key, symbol_key))
            details.add(f"text-symbol:{text.key}:{symbol_key}")
        for segment in symbol_segments:
            if not _segment_intersects_rect(segment, text.layout.bounds):
                continue
            text_symbol_pairs.add((text.key, segment.key))
            details.add(f"text-symbol:{text.key}:{segment.key}")
        for segment in wire_segments:
            if not _segment_intersects_rect(segment, text.layout.bounds):
                continue
            text_wire_pairs.add((text.key, segment.key))
            details.add(f"text-wire:{text.key}:{segment.key}")
        for stub in stubs:
            if not _segment_intersects_rect(stub, text.layout.bounds):
                continue
            text_stub_pairs.add((text.key, stub.key))
            details.add(f"text-stub:{text.key}:{stub.key}")

    return PresentationConflictReport(
        text_items=len(texts),
        text_text=len(text_text_pairs),
        text_symbol=len(text_symbol_pairs),
        text_wire=len(text_wire_pairs),
        text_stub=len(text_stub_pairs),
        details=tuple(sorted(details)),
    )


def _directional_text_layout(
    *,
    point: GridPoint,
    text: str,
    side: PortSide,
    stub_length: float,
    horizontal_gap: float,
) -> TextLayout:
    point_x = float(point.x)
    point_y = float(point.y)
    directions = {
        PortSide.LEFT: (-1.0, 0.0),
        PortSide.RIGHT: (1.0, 0.0),
        PortSide.TOP: (0.0, -1.0),
        PortSide.BOTTOM: (0.0, 1.0),
    }
    direction_x, direction_y = directions[side]
    end_x = point_x + direction_x * stub_length
    end_y = point_y + direction_y * stub_length
    width = _text_width(text)
    if side == PortSide.LEFT:
        text_x = end_x - horizontal_gap
        text_y = point_y + HORIZONTAL_BASELINE_OFFSET
        anchor = "end"
        rect = _padded_rect(
            text_x - width,
            text_y - FONT_ASCENT,
            text_x,
            text_y + FONT_DESCENT,
        )
    elif side == PortSide.RIGHT:
        text_x = end_x + horizontal_gap
        text_y = point_y + HORIZONTAL_BASELINE_OFFSET
        anchor = "start"
        rect = _padded_rect(
            text_x,
            text_y - FONT_ASCENT,
            text_x + width,
            text_y + FONT_DESCENT,
        )
    elif side == PortSide.TOP:
        text_x = point_x
        text_y = end_y - VERTICAL_TEXT_GAP - FONT_DESCENT
        anchor = "middle"
        rect = _padded_rect(
            text_x - width / 2,
            text_y - FONT_ASCENT,
            text_x + width / 2,
            text_y + FONT_DESCENT,
        )
    else:
        text_x = point_x
        text_y = end_y + VERTICAL_TEXT_GAP + FONT_ASCENT
        anchor = "middle"
        rect = _padded_rect(
            text_x - width / 2,
            text_y - FONT_ASCENT,
            text_x + width / 2,
            text_y + FONT_DESCENT,
        )
    return TextLayout(
        stub_start=(point_x, point_y),
        stub_end=(end_x, end_y),
        text_x=text_x,
        text_y=text_y,
        text_anchor=anchor,
        bounds=rect,
    )


def _visible_text_items(
    state: SchematicState,
) -> tuple[tuple[_TextItem, ...], tuple[_Segment, ...]]:
    hidden = {terminal for route in state.routes for terminal in route.hidden_terminals}
    visible_ports = tuple(
        port for port in state.ports if f"port:{port.net}" not in hidden
    )
    coincident_port_labels = {(port.point, port.net) for port in visible_ports}
    texts: list[_TextItem] = []
    stubs: list[_Segment] = []
    for port in visible_ports:
        role = _net_role(state, port.net)
        layout = port_text_layout(port, role)
        key = f"port:{port.net}"
        texts.append(_TextItem(key, layout))
        stubs.append(_Segment(key, layout.stub_start, layout.stub_end))

    for route_index, route in enumerate(state.routes):
        role = _net_role(state, route.net)
        for label_index, label in enumerate(route.labels):
            if (label.point, label.text) in coincident_port_labels:
                continue
            if role == NetRole.GROUND:
                continue
            key = f"label:{route_index}:{label_index}:{route.net}"
            if role == NetRole.POWER:
                layout = port_text_layout(
                    PortPlacement(label.visible_text, label.point, PortSide.TOP),
                    role,
                )
            else:
                layout = net_label_layout(label)
            texts.append(_TextItem(key, layout))
            stubs.append(_Segment(key, layout.stub_start, layout.stub_end))
    stubs.extend(_port_symbol_segments(state, visible_ports))
    return tuple(texts), tuple(stubs)


def _symbol_geometry(
    state: SchematicState,
) -> tuple[tuple[_Segment, ...], tuple[tuple[str, PresentationRect], ...]]:
    segments: list[_Segment] = []
    rects: list[tuple[str, PresentationRect]] = []
    hidden = {terminal for route in state.routes for terminal in route.hidden_terminals}
    for placement in state.placements:
        try:
            primitive = state.problem.primitive(placement.device)
        except KeyError:
            center_x = float(placement.center.x)
            center_y = float(placement.center.y)
            half_extent = 0.45
            key = f"device:{placement.device}"
            segments.extend(
                (
                    _Segment(
                        key,
                        (center_x - half_extent, center_y - half_extent),
                        (center_x + half_extent, center_y + half_extent),
                    ),
                    _Segment(
                        key,
                        (center_x - half_extent, center_y + half_extent),
                        (center_x + half_extent, center_y - half_extent),
                    ),
                )
            )
        else:
            if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}:
                segments.extend(
                    _mos_symbol_segments(primitive, placement, hidden=hidden)
                )
            else:
                segments.extend(
                    _diode_symbol_segments(primitive, placement, hidden=hidden)
                )
    for route in state.routes:
        for junction in route.junctions:
            rects.append(
                (
                    f"junction:{route.net}:{junction.x}:{junction.y}",
                    PresentationRect(
                        junction.x - 0.10,
                        junction.y - 0.10,
                        junction.x + 0.10,
                        junction.y + 0.10,
                    ),
                )
            )
    return tuple(segments), tuple(rects)


def _mos_symbol_segments(
    primitive: Primitive,
    placement: DevicePlacement,
    *,
    hidden: set[str],
) -> tuple[_Segment, ...]:
    """Return the line skeleton used by the IEEE MOS glyph."""

    center = (float(placement.center.x), float(placement.center.y))
    drain = _float_point(terminal_point(primitive, placement, "d"))
    source = _float_point(terminal_point(primitive, placement, "s"))
    gate = _float_point(terminal_point(primitive, placement, "g"))
    body = _float_point(terminal_point(primitive, placement, "b"))
    channel_axis = _unit_vector(center, drain)
    gate_axis = _unit_vector(center, gate)
    body_axis = _unit_vector(center, body)
    channel_center = _add_scaled(center, gate_axis, 0.44)
    drain_channel = _add_scaled(channel_center, channel_axis, 0.40)
    source_channel = _add_scaled(channel_center, channel_axis, -0.40)
    drain_bend = _add_scaled(center, channel_axis, 0.40)
    source_bend = _add_scaled(center, channel_axis, -0.40)
    gate_center = _add_scaled(center, gate_axis, 0.72)
    gate_first = _add_scaled(gate_center, channel_axis, 0.44)
    gate_second = _add_scaled(gate_center, channel_axis, -0.44)
    body_plate_center = _add_scaled(center, body_axis, 0.24)
    body_plate_first = _add_scaled(body_plate_center, channel_axis, 0.16)
    key = f"device:{primitive.name}"
    segments = [
        _Segment(key, drain_channel, source_channel),
        _Segment(key, gate_first, gate_second),
    ]
    if f"{primitive.name}.d" not in hidden:
        segments.extend(
            (
                _Segment(key, drain, drain_bend),
                _Segment(key, drain_bend, drain_channel),
            )
        )
    if f"{primitive.name}.s" not in hidden:
        segments.extend(
            (
                _Segment(key, source, source_bend),
                _Segment(key, source_bend, source_channel),
            )
        )
    if f"{primitive.name}.g" not in hidden:
        segments.append(_Segment(key, gate, gate_center))
    if f"{primitive.name}.b" not in hidden:
        segments.extend(
            (
                _Segment(key, body_plate_first, body_plate_center),
                _Segment(key, body_plate_center, body),
            )
        )
    return tuple(segments)


def _diode_symbol_segments(
    primitive: Primitive,
    placement: DevicePlacement,
    *,
    hidden: set[str],
) -> tuple[_Segment, ...]:
    """Return a conservative line skeleton for an IEEE diode glyph."""

    center = (float(placement.center.x), float(placement.center.y))
    anode = _float_point(terminal_point(primitive, placement, "a"))
    cathode = _float_point(terminal_point(primitive, placement, "c"))
    axis = _unit_vector(center, cathode)
    perpendicular = (-axis[1], axis[0])
    base = _add_scaled(center, axis, -0.26)
    tip = _add_scaled(center, axis, 0.26)
    first = _add_scaled(base, perpendicular, 0.26)
    second = _add_scaled(base, perpendicular, -0.26)
    bar_first = _add_scaled(tip, perpendicular, 0.26)
    bar_second = _add_scaled(tip, perpendicular, -0.26)
    key = f"device:{primitive.name}"
    segments = [
        _Segment(key, first, second),
        _Segment(key, first, tip),
        _Segment(key, second, tip),
        _Segment(key, bar_first, bar_second),
    ]
    if f"{primitive.name}.a" not in hidden:
        segments.append(_Segment(key, anode, base))
    if f"{primitive.name}.c" not in hidden:
        segments.append(_Segment(key, tip, cathode))
    return tuple(segments)


def _wire_segments(state: SchematicState) -> tuple[_Segment, ...]:
    segments: list[_Segment] = []
    for route in state.routes:
        for path_index, path in enumerate(route.paths):
            for segment_index, (start, end) in enumerate(
                zip(path.points[:-1], path.points[1:], strict=True)
            ):
                segments.append(
                    _Segment(
                        key=f"wire:{route.net}:{path_index}:{segment_index}",
                        start=(float(start.x), float(start.y)),
                        end=(float(end.x), float(end.y)),
                    )
                )
    return tuple(segments)


def _port_symbol_segments(
    state: SchematicState,
    ports: tuple[PortPlacement, ...],
) -> tuple[_Segment, ...]:
    segments: list[_Segment] = []
    for port in ports:
        role = _net_role(state, port.net)
        layout = port_text_layout(port, role)
        key = f"port-symbol:{port.net}"
        segments.append(_Segment(key, layout.stub_start, layout.stub_end))
        if role == NetRole.POWER:
            end_x, end_y = layout.stub_end
            wing = 0.12
            segments.extend(
                (
                    _Segment(key, (end_x - wing, end_y + wing), (end_x, end_y)),
                    _Segment(key, (end_x, end_y), (end_x + wing, end_y + wing)),
                )
            )
        elif role == NetRole.GROUND:
            end_x, end_y = layout.stub_end
            for index, half_width in enumerate((0.27, 0.18, 0.09)):
                bar_y = end_y + index * 3.2 / 24.0
                segments.append(
                    _Segment(
                        key,
                        (end_x - half_width, bar_y),
                        (end_x + half_width, bar_y),
                    )
                )
    return tuple(segments)


def _net_role(state: SchematicState, net: str) -> NetRole:
    try:
        return state.problem.net(net).role
    except KeyError:
        return NetRole.SIGNAL


def _float_point(point: GridPoint) -> tuple[float, float]:
    return float(point.x), float(point.y)


def _unit_vector(
    origin: tuple[float, float],
    target: tuple[float, float],
) -> tuple[float, float]:
    delta_x = target[0] - origin[0]
    delta_y = target[1] - origin[1]
    length = (delta_x * delta_x + delta_y * delta_y) ** 0.5
    if length == 0:
        return 0.0, 0.0
    return delta_x / length, delta_y / length


def _add_scaled(
    point: tuple[float, float],
    direction: tuple[float, float],
    distance: float,
) -> tuple[float, float]:
    return (
        point[0] + direction[0] * distance,
        point[1] + direction[1] * distance,
    )


def _text_width(text: str) -> float:
    narrow = frozenset("ilI1|.,'`")
    wide = frozenset("mwMW@%")
    width = 0.0
    for character in text:
        if character in narrow:
            width += 0.15
        elif character in wide:
            width += 0.36
        elif character.isspace():
            width += 0.14
        elif character.isupper() or character.isdigit():
            width += 0.30
        else:
            width += 0.27
    return max(0.35, width + 0.08)


def _padded_rect(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> PresentationRect:
    return PresentationRect(
        min_x - TEXT_PADDING,
        min_y - TEXT_PADDING,
        max_x + TEXT_PADDING,
        max_y + TEXT_PADDING,
    )


def _segment_intersects_rect(segment: _Segment, rect: PresentationRect) -> bool:
    start_x, start_y = segment.start
    end_x, end_y = segment.end
    if start_y == end_y:
        return rect.min_y < start_y < rect.max_y and max(
            min(start_x, end_x), rect.min_x
        ) < min(max(start_x, end_x), rect.max_x)
    if start_x == end_x:
        return rect.min_x < start_x < rect.max_x and max(
            min(start_y, end_y), rect.min_y
        ) < min(max(start_y, end_y), rect.max_y)
    segment_box = PresentationRect(
        min(start_x, end_x),
        min(start_y, end_y),
        max(start_x, end_x),
        max(start_y, end_y),
    )
    return rect.overlaps(segment_box)

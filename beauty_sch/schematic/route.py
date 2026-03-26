"""Orthogonal routing on top of placed schematic geometry."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from beauty_sch.schematic.draw_ir import (
    DrawCell,
    Junction,
    PinAnchor,
    Symbol,
    Wire,
    WireSegment,
)
from beauty_sch.schematic.place import PlacedBlock, PlacementResult

KEEP_OUT_MARGIN = 10.0
ROUTE_TRACK_STEP = 10.0
ANCHOR_ESCAPE_LENGTH = 15.0
MAX_ROUTE_LENGTH_FACTOR = 1.7
MAX_ACCEPTABLE_LIGHT_CONFLICTS = 0


@dataclass(frozen=True, slots=True)
class ObstacleBox:
    """One symbol obstacle with body and expanded keep-out extents."""

    symbol_id: str
    left: float
    top: float
    right: float
    bottom: float
    keepout_left: float
    keepout_top: float
    keepout_right: float
    keepout_bottom: float


@dataclass(frozen=True, slots=True)
class RouteScore:
    """Deterministic route score for one candidate path."""

    body_conflicts: int
    light_conflicts: int
    total_length: float
    bend_count: int
    order: int


def route_placement(placement: PlacementResult) -> DrawCell:
    """Route power and signal nets for a placed cell.

    The router is intentionally conservative and deterministic:
    - preserve existing placed template-local wires
    - add vertical rail connections for `VDD`/`VSS`
    - try a small set of obstacle-aware orthogonal signal routes
    - degrade crowded routes to `stub + label`
    """

    base = placement.draw_cell
    rails_by_name = {rail.name: rail for rail in base.rails}
    power_nets = frozenset(rails_by_name)
    obstacles = _collect_obstacles(base.symbols)

    routed_wires = list(base.wires)
    routed_junctions = list(base.junctions)

    seen_wire_signatures: set[
        tuple[str, tuple[tuple[float, float, float, float], ...]]
    ] = {_wire_signature(wire) for wire in routed_wires}
    seen_junctions: set[tuple[float, float]] = {(j.x, j.y) for j in routed_junctions}

    net_to_anchors = _collect_net_anchors(placement.placed_blocks)

    for net in sorted(power_nets):
        rail = rails_by_name.get(net)
        if rail is None:
            continue
        rail_anchors = _unique_anchor_points(
            _sorted_anchors(net_to_anchors.get(net, ()))
        )
        for anchor in rail_anchors:
            segments = _compact_segments(
                (WireSegment(x1=anchor.x, y1=anchor.y, x2=anchor.x, y2=rail.y),)
            )
            _append_wire_if_new(
                routed_wires,
                seen_wire_signatures,
                Wire(net=net, segments=segments, label=None),
            )

    signal_nets = sorted(net for net in net_to_anchors if net not in power_nets)
    for net in signal_nets:
        anchors = _unique_anchor_points(_sorted_anchors(net_to_anchors[net]))
        if len(anchors) < 2:
            continue
        if len(anchors) == 2:
            wire = _route_two_anchor_net(net, anchors[0], anchors[1], obstacles)
            junctions: tuple[Junction, ...] = ()
        else:
            wire, junctions = _route_branch_net(net, anchors, obstacles)

        _append_wire_if_new(routed_wires, seen_wire_signatures, wire)
        for junction in junctions:
            key = (junction.x, junction.y)
            if key in seen_junctions:
                continue
            seen_junctions.add(key)
            routed_junctions.append(junction)

    return DrawCell(
        name=base.name,
        width=base.width,
        height=base.height,
        symbols=list(base.symbols),
        wires=routed_wires,
        junctions=routed_junctions,
        rails=list(base.rails),
    )


def _collect_obstacles(symbols: Iterable[Symbol]) -> tuple[ObstacleBox, ...]:
    return tuple(
        ObstacleBox(
            symbol_id=symbol.symbol_id,
            left=symbol.x,
            top=symbol.y,
            right=symbol.x + symbol.width,
            bottom=symbol.y + symbol.height,
            keepout_left=symbol.x - KEEP_OUT_MARGIN,
            keepout_top=symbol.y - KEEP_OUT_MARGIN,
            keepout_right=symbol.x + symbol.width + KEEP_OUT_MARGIN,
            keepout_bottom=symbol.y + symbol.height + KEEP_OUT_MARGIN,
        )
        for symbol in symbols
    )


def _collect_net_anchors(
    placed_blocks: tuple[PlacedBlock, ...],
) -> dict[str, list[PinAnchor]]:
    net_to_anchors: dict[str, list[PinAnchor]] = {}
    for placed_block in placed_blocks:
        for pin, local_anchor in placed_block.assembled.iter_pin_anchors():
            absolute_anchor = PinAnchor(
                name=local_anchor.name,
                x=local_anchor.x + placed_block.origin_x,
                y=local_anchor.y + placed_block.origin_y,
                side=local_anchor.side,
            )
            net_to_anchors.setdefault(pin.net, []).append(absolute_anchor)
    return net_to_anchors


def _sorted_anchors(anchors: Iterable[PinAnchor]) -> tuple[PinAnchor, ...]:
    return tuple(sorted(anchors, key=lambda anchor: (anchor.x, anchor.y, anchor.name)))


def _unique_anchor_points(anchors: tuple[PinAnchor, ...]) -> tuple[PinAnchor, ...]:
    unique: list[PinAnchor] = []
    seen: set[tuple[float, float]] = set()
    for anchor in anchors:
        key = (anchor.x, anchor.y)
        if key in seen:
            continue
        seen.add(key)
        unique.append(anchor)
    return tuple(unique)


def _route_two_anchor_net(
    net: str,
    a: PinAnchor,
    b: PinAnchor,
    obstacles: tuple[ObstacleBox, ...],
) -> Wire:
    candidates: list[tuple[RouteScore, tuple[WireSegment, ...]]] = []
    base_length = _manhattan_distance(a, b)
    max_length = base_length * MAX_ROUTE_LENGTH_FACTOR

    for order, segments in enumerate(_iter_pair_candidates(a, b, obstacles)):
        compact = _compact_segments(segments)
        if not compact:
            continue
        total_length = _segments_total_length(compact)
        if total_length > max_length:
            continue
        score = _score_segments(compact, obstacles, (a, b), order)
        candidates.append((score, compact))

    if candidates:
        best_score, best_segments = min(
            candidates,
            key=lambda item: (
                item[0].body_conflicts,
                item[0].light_conflicts,
                item[0].total_length,
                item[0].bend_count,
                item[0].order,
            ),
        )
        if (
            best_score.body_conflicts == 0
            and best_score.light_conflicts <= MAX_ACCEPTABLE_LIGHT_CONFLICTS
        ):
            return Wire(net=net, segments=best_segments, label=None)

    return Wire(net=net, segments=_build_stub_segments((a, b)), label=net)


def _route_branch_net(
    net: str,
    anchors: tuple[PinAnchor, ...],
    obstacles: tuple[ObstacleBox, ...],
) -> tuple[Wire, tuple[Junction, ...]]:
    segments, junctions = _route_branch(anchors)
    score = _score_segments(segments, obstacles, anchors, order=0)
    if (
        score.body_conflicts == 0
        and score.light_conflicts <= MAX_ACCEPTABLE_LIGHT_CONFLICTS
    ):
        return Wire(net=net, segments=segments, label=net), junctions
    return Wire(net=net, segments=_build_stub_segments(anchors), label=net), ()


def _iter_pair_candidates(
    a: PinAnchor,
    b: PinAnchor,
    obstacles: tuple[ObstacleBox, ...],
) -> tuple[tuple[WireSegment, ...], ...]:
    candidates: list[tuple[WireSegment, ...]] = []
    candidates.append(_route_direct_or_x_first(a, b))
    if a.x != b.x and a.y != b.y:
        candidates.append(_route_y_first(a, b))

    candidate_xs = {
        obstacle.keepout_left - ROUTE_TRACK_STEP for obstacle in obstacles
    } | {obstacle.keepout_right + ROUTE_TRACK_STEP for obstacle in obstacles}
    candidate_ys = {
        obstacle.keepout_top - ROUTE_TRACK_STEP for obstacle in obstacles
    } | {obstacle.keepout_bottom + ROUTE_TRACK_STEP for obstacle in obstacles}

    for via_x in sorted(candidate_xs):
        candidates.append(_route_via_x(a, b, via_x))
    for via_y in sorted(candidate_ys):
        candidates.append(_route_via_y(a, b, via_y))

    unique: list[tuple[WireSegment, ...]] = []
    seen: set[tuple[tuple[float, float, float, float], ...]] = set()
    for candidate in candidates:
        compact = _compact_segments(candidate)
        signature = tuple(_segment_signature(segment) for segment in compact)
        if not signature or signature in seen:
            continue
        seen.add(signature)
        unique.append(compact)
    return tuple(unique)


def _route_direct_or_x_first(a: PinAnchor, b: PinAnchor) -> tuple[WireSegment, ...]:
    if a.x == b.x or a.y == b.y:
        return (WireSegment(x1=a.x, y1=a.y, x2=b.x, y2=b.y),)
    return (
        WireSegment(x1=a.x, y1=a.y, x2=b.x, y2=a.y),
        WireSegment(x1=b.x, y1=a.y, x2=b.x, y2=b.y),
    )


def _route_y_first(a: PinAnchor, b: PinAnchor) -> tuple[WireSegment, ...]:
    return (
        WireSegment(x1=a.x, y1=a.y, x2=a.x, y2=b.y),
        WireSegment(x1=a.x, y1=b.y, x2=b.x, y2=b.y),
    )


def _route_via_x(a: PinAnchor, b: PinAnchor, via_x: float) -> tuple[WireSegment, ...]:
    return (
        WireSegment(x1=a.x, y1=a.y, x2=via_x, y2=a.y),
        WireSegment(x1=via_x, y1=a.y, x2=via_x, y2=b.y),
        WireSegment(x1=via_x, y1=b.y, x2=b.x, y2=b.y),
    )


def _route_via_y(a: PinAnchor, b: PinAnchor, via_y: float) -> tuple[WireSegment, ...]:
    return (
        WireSegment(x1=a.x, y1=a.y, x2=a.x, y2=via_y),
        WireSegment(x1=a.x, y1=via_y, x2=b.x, y2=via_y),
        WireSegment(x1=b.x, y1=via_y, x2=b.x, y2=b.y),
    )


def _route_branch(
    anchors: tuple[PinAnchor, ...],
) -> tuple[tuple[WireSegment, ...], tuple[Junction, ...]]:
    hub = anchors[len(anchors) // 2]
    segments: list[WireSegment] = []
    for anchor in anchors:
        if anchor.x == hub.x and anchor.y == hub.y:
            continue
        segments.extend(_route_direct_or_x_first(hub, anchor))
    return _compact_segments(tuple(segments)), (Junction(x=hub.x, y=hub.y),)


def _build_stub_segments(anchors: tuple[PinAnchor, ...]) -> tuple[WireSegment, ...]:
    return _compact_segments(
        tuple(_stub_segment(anchor) for anchor in _sorted_anchors(anchors))
    )


def _stub_segment(anchor: PinAnchor) -> WireSegment:
    if anchor.side == "left":
        return WireSegment(
            x1=anchor.x, y1=anchor.y, x2=anchor.x - ROUTE_TRACK_STEP, y2=anchor.y
        )
    if anchor.side == "right":
        return WireSegment(
            x1=anchor.x, y1=anchor.y, x2=anchor.x + ROUTE_TRACK_STEP, y2=anchor.y
        )
    if anchor.side == "top":
        return WireSegment(
            x1=anchor.x, y1=anchor.y, x2=anchor.x, y2=anchor.y - ROUTE_TRACK_STEP
        )
    return WireSegment(
        x1=anchor.x, y1=anchor.y, x2=anchor.x, y2=anchor.y + ROUTE_TRACK_STEP
    )


def _score_segments(
    segments: tuple[WireSegment, ...],
    obstacles: tuple[ObstacleBox, ...],
    anchors: tuple[PinAnchor, ...],
    order: int,
) -> RouteScore:
    body_conflicts = 0
    light_conflicts = 0
    for segment in segments:
        trimmed = _trim_segment_for_anchor_exemptions(segment, anchors)
        if trimmed is None:
            continue
        for obstacle in obstacles:
            if _segment_intersects_box(
                trimmed,
                obstacle.left,
                obstacle.top,
                obstacle.right,
                obstacle.bottom,
            ):
                body_conflicts += 1
                continue
            if _segment_intersects_box(
                trimmed,
                obstacle.keepout_left,
                obstacle.keepout_top,
                obstacle.keepout_right,
                obstacle.keepout_bottom,
            ):
                light_conflicts += 1
    return RouteScore(
        body_conflicts=body_conflicts,
        light_conflicts=light_conflicts,
        total_length=_segments_total_length(segments),
        bend_count=max(0, len(segments) - 1),
        order=order,
    )


def _trim_segment_for_anchor_exemptions(
    segment: WireSegment, anchors: tuple[PinAnchor, ...]
) -> WireSegment | None:
    x1 = segment.x1
    y1 = segment.y1
    x2 = segment.x2
    y2 = segment.y2

    for anchor in anchors:
        if (x1, y1) == (anchor.x, anchor.y) and _moves_outward_from_anchor(
            anchor, x1, y1, x2, y2
        ):
            x1, y1 = _advance_point(x1, y1, x2, y2, ANCHOR_ESCAPE_LENGTH)
        if (x2, y2) == (anchor.x, anchor.y) and _moves_outward_from_anchor(
            anchor, x2, y2, x1, y1
        ):
            x2, y2 = _advance_point(x2, y2, x1, y1, ANCHOR_ESCAPE_LENGTH)

    if x1 == x2 and y1 == y2:
        return None
    return WireSegment(x1=x1, y1=y1, x2=x2, y2=y2)


def _moves_outward_from_anchor(
    anchor: PinAnchor, x1: float, y1: float, x2: float, y2: float
) -> bool:
    if anchor.side == "left":
        return y1 == y2 and x2 < x1
    if anchor.side == "right":
        return y1 == y2 and x2 > x1
    if anchor.side == "top":
        return x1 == x2 and y2 < y1
    if anchor.side == "bottom":
        return x1 == x2 and y2 > y1
    return False


def _advance_point(
    x1: float, y1: float, x2: float, y2: float, distance: float
) -> tuple[float, float]:
    span = abs(x2 - x1) + abs(y2 - y1)
    if span <= distance:
        return (x2, y2)
    if x1 == x2:
        step = distance if y2 > y1 else -distance
        return (x1, y1 + step)
    step = distance if x2 > x1 else -distance
    return (x1 + step, y1)


def _segment_intersects_box(
    segment: WireSegment,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> bool:
    if segment.y1 == segment.y2:
        y = segment.y1
        if not (top < y < bottom):
            return False
        seg_left = min(segment.x1, segment.x2)
        seg_right = max(segment.x1, segment.x2)
        return seg_left < right and seg_right > left
    if segment.x1 == segment.x2:
        x = segment.x1
        if not (left < x < right):
            return False
        seg_top = min(segment.y1, segment.y2)
        seg_bottom = max(segment.y1, segment.y2)
        return seg_top < bottom and seg_bottom > top
    raise ValueError("Only orthogonal routing segments are supported")


def _manhattan_distance(a: PinAnchor, b: PinAnchor) -> float:
    return abs(a.x - b.x) + abs(a.y - b.y)


def _segments_total_length(segments: tuple[WireSegment, ...]) -> float:
    return sum(
        abs(segment.x2 - segment.x1) + abs(segment.y2 - segment.y1)
        for segment in segments
    )


def _compact_segments(segments: tuple[WireSegment, ...]) -> tuple[WireSegment, ...]:
    compact: list[WireSegment] = []
    seen: set[tuple[float, float, float, float]] = set()
    for segment in segments:
        if segment.x1 == segment.x2 and segment.y1 == segment.y2:
            continue
        signature = _segment_signature(segment)
        if signature in seen:
            continue
        seen.add(signature)
        compact.append(segment)
    return tuple(compact)


def _append_wire_if_new(
    wires: list[Wire],
    seen: set[tuple[str, tuple[tuple[float, float, float, float], ...]]],
    wire: Wire,
) -> None:
    if not wire.segments:
        return
    signature = _wire_signature(wire)
    if signature in seen:
        return
    seen.add(signature)
    wires.append(wire)


def _wire_signature(
    wire: Wire,
) -> tuple[str, tuple[tuple[float, float, float, float], ...]]:
    return (
        wire.net,
        tuple(sorted(_segment_signature(segment) for segment in wire.segments)),
    )


def _segment_signature(segment: WireSegment) -> tuple[float, float, float, float]:
    start = (segment.x1, segment.y1)
    end = (segment.x2, segment.y2)
    if start <= end:
        return (segment.x1, segment.y1, segment.x2, segment.y2)
    return (segment.x2, segment.y2, segment.x1, segment.y1)

"""Orthogonal routing on top of placed schematic geometry."""

from __future__ import annotations

from collections.abc import Iterable

from beauty_sch.schematic.draw_ir import (
    DrawCell,
    Junction,
    PinAnchor,
    Wire,
    WireSegment,
)
from beauty_sch.schematic.place import PlacedBlock, PlacementResult


def route_placement(placement: PlacementResult) -> DrawCell:
    """Route power and signal nets for a placed cell.

    The router is intentionally minimal and deterministic:
    - preserve existing placed template-local wires
    - add vertical rail connections for `VDD`/`VSS`
    - add orthogonal signal routes for multi-anchor nets
    """

    base = placement.draw_cell
    rails_by_name = {rail.name: rail for rail in base.rails}
    power_nets = frozenset(rails_by_name)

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
            segments = _route_pair(anchors[0], anchors[1])
            junctions: tuple[Junction, ...] = ()
            label: str | None = None
        else:
            segments, junctions = _route_branch(anchors)
            label = net

        _append_wire_if_new(
            routed_wires,
            seen_wire_signatures,
            Wire(net=net, segments=segments, label=label),
        )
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


def _route_pair(a: PinAnchor, b: PinAnchor) -> tuple[WireSegment, ...]:
    if a.x == b.x or a.y == b.y:
        return _compact_segments((WireSegment(x1=a.x, y1=a.y, x2=b.x, y2=b.y),))
    return _compact_segments(
        (
            WireSegment(x1=a.x, y1=a.y, x2=b.x, y2=a.y),
            WireSegment(x1=b.x, y1=a.y, x2=b.x, y2=b.y),
        )
    )


def _route_branch(
    anchors: tuple[PinAnchor, ...],
) -> tuple[tuple[WireSegment, ...], tuple[Junction, ...]]:
    hub = anchors[len(anchors) // 2]
    segments: list[WireSegment] = []
    for anchor in anchors:
        if anchor.x == hub.x and anchor.y == hub.y:
            continue
        segments.extend(_route_pair(hub, anchor))
    return _compact_segments(tuple(segments)), (Junction(x=hub.x, y=hub.y),)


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

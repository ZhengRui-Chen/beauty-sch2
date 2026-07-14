"""Immutable grid-based IR shared by schematic drawing stages.

The drawing IR deliberately keeps the original CDL primitives.  Semantic graph
reductions may provide hints to an algorithm, but they are never the electrical
source of truth for placement, routing, or final validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from beauty_sch.cdl import DeviceKind, NetRole

SCHEMA_VERSION = 1


class DrawingStage(StrEnum):
    """Ordered stages in the schematic drawing flow."""

    INPUT = "input"
    PARTITION = "partition"
    PLACE = "place"
    ROUTE = "route"
    TIDY = "tidy"


class Orientation(StrEnum):
    """Supported primitive orientations on the logical grid."""

    NORMAL = "normal"
    FLIP_VERTICAL = "flip_vertical"
    MIRROR_HORIZONTAL = "mirror_horizontal"
    ROTATE_90 = "rotate_90"
    ROTATE_180 = "rotate_180"
    ROTATE_270 = "rotate_270"
    MIRROR_ROTATE_90 = "mirror_rotate_90"
    MIRROR_ROTATE_270 = "mirror_rotate_270"


class PortSide(StrEnum):
    """Side of the schematic canvas used by a port."""

    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


@dataclass(frozen=True, slots=True, order=True)
class GridPoint:
    """An integer point on the logical schematic grid."""

    x: int
    y: int

    def manhattan_distance(self, other: GridPoint) -> int:
        """Return the Manhattan distance to ``other``."""

        return abs(self.x - other.x) + abs(self.y - other.y)


@dataclass(frozen=True, slots=True)
class GridBounds:
    """Inclusive bounding box on the logical grid."""

    min_x: int
    min_y: int
    max_x: int
    max_y: int

    def __post_init__(self) -> None:
        if self.min_x > self.max_x or self.min_y > self.max_y:
            raise ValueError("GridBounds minimum must not exceed maximum")

    @property
    def width(self) -> int:
        """Return the inclusive grid width."""

        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        """Return the inclusive grid height."""

        return self.max_y - self.min_y + 1

    def contains(self, point: GridPoint) -> bool:
        """Return whether ``point`` lies inside the bounds."""

        return (
            self.min_x <= point.x <= self.max_x and self.min_y <= point.y <= self.max_y
        )


@dataclass(frozen=True, slots=True)
class PrimitivePin:
    """A CDL primitive terminal and the net attached to it."""

    terminal: str
    net: str


@dataclass(frozen=True, slots=True)
class Primitive:
    """An abstract device whose electrical identity survives every stage."""

    name: str
    kind: DeviceKind
    model: str
    pins: tuple[PrimitivePin, ...]
    params: tuple[tuple[str, str], ...] = ()

    def net_for(self, terminal: str) -> str:
        """Return the net connected to ``terminal``."""

        for pin in self.pins:
            if pin.terminal == terminal:
                return pin.net
        raise KeyError(f"Unknown terminal {self.name}.{terminal}")


@dataclass(frozen=True, slots=True)
class DrawingNet:
    """A net and the schematic-level metadata inferred for it."""

    name: str
    role: NetRole
    is_port: bool


@dataclass(frozen=True, slots=True)
class SchematicProblem:
    """Canonical, immutable input to the drawing algorithms."""

    cell_name: str
    ports: tuple[str, ...]
    primitives: tuple[Primitive, ...]
    nets: tuple[DrawingNet, ...]

    def primitive(self, name: str) -> Primitive:
        """Look up a primitive by instance name."""

        for primitive in self.primitives:
            if primitive.name == name:
                return primitive
        raise KeyError(name)

    def net(self, name: str) -> DrawingNet:
        """Look up a net by name."""

        for net in self.nets:
            if net.name == name:
                return net
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class Partition:
    """A non-overlapping group of primitive instance names."""

    name: str
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DevicePlacement:
    """Location and orientation of one primitive symbol."""

    device: str
    center: GridPoint
    orientation: Orientation = Orientation.NORMAL


@dataclass(frozen=True, slots=True)
class PortPlacement:
    """Location and canvas side of one cell port."""

    net: str
    point: GridPoint
    side: PortSide


@dataclass(frozen=True, slots=True)
class WirePath:
    """One connected orthogonal polyline belonging to a net route."""

    points: tuple[GridPoint, ...]


@dataclass(frozen=True, slots=True)
class NetLabel:
    """A named electrical label attached to one point of a net route.

    Multiple labels with the same ``text`` on one route denote a virtual
    connection: the renderer need not draw a wire between them.  ``side`` is
    only a presentation hint describing where the label extends from its
    attachment point.  ``display_text`` may provide a human-facing alias while
    ``text`` remains the exact CDL net name used for electrical validation.
    """

    point: GridPoint
    text: str
    side: PortSide = PortSide.RIGHT
    display_text: str | None = None

    @property
    def visible_text(self) -> str:
        """Return the publication label without changing electrical identity."""

        return self.display_text or self.text


@dataclass(frozen=True, slots=True)
class NetRoute:
    """Geometry and presentation metadata for one electrical net.

    ``hidden_terminals`` contains the stable identifiers returned by
    :func:`route_pin_points`, for example ``M1.b`` or ``port:CLK`` when that
    port is represented by checked local labels. Hiding is visual only and is
    deliberately distinct from ``unrouted_terminals``.
    """

    net: str
    paths: tuple[WirePath, ...]
    junctions: tuple[GridPoint, ...] = ()
    unrouted_terminals: tuple[str, ...] = ()
    labels: tuple[NetLabel, ...] = ()
    hidden_terminals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SchematicState:
    """An immutable checkpoint passed between drawing stages."""

    problem: SchematicProblem
    stage: DrawingStage = DrawingStage.INPUT
    algorithm: str = "cdl"
    partitions: tuple[Partition, ...] = ()
    placements: tuple[DevicePlacement, ...] = ()
    ports: tuple[PortPlacement, ...] = ()
    routes: tuple[NetRoute, ...] = ()
    annotations: tuple[tuple[str, str], ...] = ()
    schema_version: int = SCHEMA_VERSION

    def placement(self, device: str) -> DevicePlacement:
        """Look up a device placement."""

        for placement in self.placements:
            if placement.device == device:
                return placement
        raise KeyError(device)

    def port(self, net: str) -> PortPlacement:
        """Look up a port placement."""

        for port in self.ports:
            if port.net == net:
                return port
        raise KeyError(net)

    def with_annotation(self, key: str, value: str) -> SchematicState:
        """Return a copy with a stable key/value annotation."""

        values = dict(self.annotations)
        values[key] = value
        return replace(self, annotations=tuple(sorted(values.items())))

    @property
    def bounds(self) -> GridBounds | None:
        """Return bounds covering placed devices, ports, and route points."""

        points: list[GridPoint] = [placement.center for placement in self.placements]
        points.extend(port.point for port in self.ports)
        for route in self.routes:
            for path in route.paths:
                points.extend(path.points)
            points.extend(label.point for label in route.labels)
        if not points:
            return None
        return GridBounds(
            min(point.x for point in points),
            min(point.y for point in points),
            max(point.x for point in points),
            max(point.y for point in points),
        )

    @property
    def presentation_bounds(self) -> GridBounds | None:
        """Return bounds of the visible scene, including rendered label text."""

        hidden = {
            terminal for route in self.routes for terminal in route.hidden_terminals
        }
        points: list[GridPoint] = [placement.center for placement in self.placements]
        for port in self.ports:
            if f"port:{port.net}" in hidden:
                continue
            points.append(port.point)
            points.extend(_text_extent_points(port.point, port.net, port.side))
        for route in self.routes:
            for path in route.paths:
                points.extend(path.points)
            for label in route.labels:
                points.append(label.point)
                points.extend(
                    _text_extent_points(label.point, label.visible_text, label.side)
                )
        if not points:
            return None
        return GridBounds(
            min(point.x for point in points),
            min(point.y for point in points),
            max(point.x for point in points),
            max(point.y for point in points),
        )


def terminal_point(
    primitive: Primitive,
    placement: DevicePlacement,
    terminal: str,
) -> GridPoint:
    """Return a primitive terminal's fixed grid anchor.

    Anchors are part of the algorithmic geometry, not the visual skin.  A skin
    may draw a transistor differently but must preserve these anchors.
    """

    center = placement.center
    if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}:
        anchors = {
            "g": (-1, 0),
            "b": (1, 0),
            "d": (0, -1),
            "s": (0, 1),
        }
        try:
            dx, dy = anchors[terminal]
        except KeyError as error:
            raise KeyError(f"Unknown MOS terminal {terminal!r}") from error
        dx, dy = _orient_delta(dx, dy, placement.orientation)
        return GridPoint(center.x + dx, center.y + dy)

    if primitive.kind == DeviceKind.DIODE:
        anchors = {"a": (-1, 0), "c": (1, 0)}
        try:
            dx, dy = anchors[terminal]
        except KeyError as error:
            raise KeyError(f"Unknown diode terminal {terminal!r}") from error
        dx, dy = _orient_delta(dx, dy, placement.orientation)
        return GridPoint(center.x + dx, center.y + dy)

    raise AssertionError(f"Unhandled primitive kind: {primitive.kind}")


def _orient_delta(dx: int, dy: int, orientation: Orientation) -> tuple[int, int]:
    """Apply a device orientation to a local grid delta.

    Rotations are clockwise in schematic/SVG coordinates, where positive
    ``y`` points down.  ``FLIP_VERTICAL`` retains its original compatibility
    semantics: it mirrors top and bottom while leaving left and right fixed.
    """

    if orientation == Orientation.NORMAL:
        return dx, dy
    if orientation == Orientation.FLIP_VERTICAL:
        return dx, -dy
    if orientation == Orientation.MIRROR_HORIZONTAL:
        return -dx, dy
    if orientation == Orientation.ROTATE_90:
        return -dy, dx
    if orientation == Orientation.ROTATE_180:
        return -dx, -dy
    if orientation == Orientation.ROTATE_270:
        return dy, -dx
    if orientation == Orientation.MIRROR_ROTATE_90:
        return -dy, -dx
    if orientation == Orientation.MIRROR_ROTATE_270:
        return dy, dx
    raise AssertionError(f"Unhandled orientation: {orientation}")


def _text_extent_points(
    point: GridPoint,
    text: str,
    side: PortSide,
) -> tuple[GridPoint, ...]:
    """Approximate the far edges of SVG label text in logical grid units."""

    extent = max(1, math.ceil(len(text) * 0.18 + 1.0))
    if side == PortSide.LEFT:
        return (GridPoint(point.x - extent, point.y),)
    if side == PortSide.RIGHT:
        return (GridPoint(point.x + extent, point.y),)
    half_width = max(1, math.ceil(extent / 2))
    if side == PortSide.TOP:
        return (
            GridPoint(point.x - half_width, point.y - 1),
            GridPoint(point.x + half_width, point.y - 1),
        )
    return (
        GridPoint(point.x - half_width, point.y + 1),
        GridPoint(point.x + half_width, point.y + 1),
    )


def route_pin_points(
    state: SchematicState, net: str
) -> tuple[tuple[str, GridPoint], ...]:
    """Return stable labels and anchor points that must be connected for ``net``."""

    points: list[tuple[str, GridPoint]] = []
    for primitive in state.problem.primitives:
        try:
            placement = state.placement(primitive.name)
        except KeyError:
            continue
        for pin in primitive.pins:
            if pin.net == net:
                points.append(
                    (
                        f"{primitive.name}.{pin.terminal}",
                        terminal_point(primitive, placement, pin.terminal),
                    )
                )
    try:
        port = state.port(net)
    except KeyError:
        pass
    else:
        points.append((f"port:{net}", port.point))
    return tuple(points)


def expand_path(path: WirePath) -> tuple[tuple[GridPoint, GridPoint], ...]:
    """Expand an orthogonal polyline into canonical unit edges."""

    edges: list[tuple[GridPoint, GridPoint]] = []
    for start, end in zip(path.points[:-1], path.points[1:], strict=True):
        if start.x != end.x and start.y != end.y:
            raise ValueError(f"Non-orthogonal segment: {start!r} -> {end!r}")
        dx = 0 if start.x == end.x else (1 if end.x > start.x else -1)
        dy = 0 if start.y == end.y else (1 if end.y > start.y else -1)
        current = start
        while current != end:
            following = GridPoint(current.x + dx, current.y + dy)
            edge = (
                (current, following) if current <= following else (following, current)
            )
            edges.append(edge)
            current = following
    return tuple(edges)

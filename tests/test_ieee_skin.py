"""Structural visual contracts for the IEEE publication schematic skin.

These tests deliberately check the rendered vector scene instead of taking a
pixel screenshot.  They protect the visual language that must survive normal
placement/routing improvements: monochrome line art, conventional MOS glyphs,
publication typography, schematic terminals, and undecorated wire crossings.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import pairwise
from xml.etree import ElementTree

import pytest

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing import (
    DevicePlacement,
    DrawingNet,
    DrawingStage,
    GridPoint,
    IeeeSkin,
    NetRoute,
    PortPlacement,
    PortSide,
    Primitive,
    PrimitivePin,
    SchematicProblem,
    SchematicState,
    SkinMetrics,
    SvgRenderer,
    WirePath,
    draw_subckt,
    evaluate_routing,
    terminal_point,
)
from tests.test_drawing_pipeline import _subckt

_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_RGB_COLOR_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,[^)]*)?\)$",
    re.IGNORECASE,
)
_CSS_COLOR_DECL_RE = re.compile(
    r"(?<![-\w])(?:stroke|fill|color)\s*:\s*([^;}]+)",
    re.IGNORECASE,
)
_CSS_VARIABLE_RE = re.compile(r"(--[\w-]+)\s*:\s*([^;}]+)")
_FONT_DECL_RE = re.compile(
    r"(?<![-\w])font(?:-family|-size)?\s*:\s*([^;}]+)",
    re.IGNORECASE,
)
_FONT_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)(pt|px)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _SvgLine:
    """Two endpoints extracted from an SVG line primitive."""

    first: tuple[float, float]
    second: tuple[float, float]

    @property
    def vector(self) -> tuple[float, float]:
        """Return the directed line vector."""

        return (
            self.second[0] - self.first[0],
            self.second[1] - self.first[1],
        )

    @property
    def midpoint(self) -> tuple[float, float]:
        """Return the line midpoint."""

        return (
            (self.first[0] + self.second[0]) / 2.0,
            (self.first[1] + self.second[1]) / 2.0,
        )


def _render_fixture(fixture: str) -> tuple[SchematicState, ElementTree.Element]:
    """Run one real fixture and parse its default IEEE SVG."""

    state = draw_subckt(_subckt(fixture)).final_state
    return state, ElementTree.fromstring(SvgRenderer().render(state))


def _tag(element: ElementTree.Element) -> str:
    """Return an XML local tag name without its namespace."""

    return element.tag.rsplit("}", 1)[-1]


def _class_tokens(element: ElementTree.Element) -> set[str]:
    """Return the whitespace-separated SVG class tokens."""

    return set(element.attrib.get("class", "").split())


def _elements_with_class(
    root: ElementTree.Element, class_name: str
) -> list[ElementTree.Element]:
    """Find descendants carrying one class token."""

    return [element for element in root.iter() if class_name in _class_tokens(element)]


def _elements_with_attribute(
    root: ElementTree.Element, attribute: str, value: str
) -> list[ElementTree.Element]:
    """Find descendants with one exact semantic SVG attribute."""

    return [
        element for element in root.iter() if element.attrib.get(attribute) == value
    ]


def _only(items: list[ElementTree.Element]) -> ElementTree.Element:
    """Return the sole element in a structural query."""

    assert len(items) == 1
    return items[0]


def _part(group: ElementTree.Element, name: str) -> ElementTree.Element:
    """Return one named semantic symbol part from an SVG group."""

    return _only(_elements_with_attribute(group, "data-symbol-part", name))


def _line(element: ElementTree.Element) -> _SvgLine:
    """Decode a semantic SVG line primitive."""

    assert _tag(element) == "line"
    return _SvgLine(
        first=(float(element.attrib["x1"]), float(element.attrib["y1"])),
        second=(float(element.attrib["x2"]), float(element.attrib["y2"])),
    )


def _points(
    element: ElementTree.Element, expected_tag: str
) -> tuple[tuple[float, float], ...]:
    """Decode the point list of an SVG polyline or polygon."""

    assert _tag(element) == expected_tag
    numbers = tuple(
        float(value) for value in _NUMBER_RE.findall(element.attrib["points"])
    )
    assert len(numbers) >= 4
    assert len(numbers) % 2 == 0
    return tuple(zip(numbers[0::2], numbers[1::2], strict=True))


def _cross(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return the two-dimensional vector cross product."""

    return first[0] * second[1] - first[1] * second[0]


def _dot(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return the vector dot product."""

    return first[0] * second[0] + first[1] * second[1]


def _parallel(first: _SvgLine, second: _SvgLine) -> bool:
    """Return whether two non-degenerate SVG lines are parallel."""

    denominator = math.hypot(*first.vector) * math.hypot(*second.vector)
    assert denominator > 0.0
    return abs(_cross(first.vector, second.vector)) <= denominator * 1e-5


def _perpendicular(first: _SvgLine, second: _SvgLine) -> bool:
    """Return whether two non-degenerate SVG lines are perpendicular."""

    denominator = math.hypot(*first.vector) * math.hypot(*second.vector)
    assert denominator > 0.0
    return abs(_dot(first.vector, second.vector)) <= denominator * 1e-5


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return Euclidean point distance."""

    return math.hypot(first[0] - second[0], first[1] - second[1])


def _touches(first: _SvgLine, second: _SvgLine, tolerance: float = 0.08) -> bool:
    """Return whether the two finite lines share an endpoint."""

    return any(
        _distance(first_point, second_point) <= tolerance
        for first_point in (first.first, first.second)
        for second_point in (second.first, second.second)
    )


def _parallel_distance(first: _SvgLine, second: _SvgLine) -> float:
    """Return the perpendicular separation of two parallel lines."""

    assert _parallel(first, second)
    length = math.hypot(*first.vector)
    delta = (
        second.midpoint[0] - first.midpoint[0],
        second.midpoint[1] - first.midpoint[1],
    )
    return abs(_cross(delta, first.vector)) / length


def _folded_terminal_lead(
    group: ElementTree.Element,
    part: str,
    terminal_suffix: str,
    channel: _SvgLine,
) -> tuple[tuple[float, float], ...]:
    """Validate and return one terminal-to-rail-to-channel MOS lead."""

    element = _part(group, part)
    points = _points(element, "polyline")

    assert len(points) == 3
    assert element.attrib["data-terminal"].endswith(terminal_suffix)
    terminal_to_bend = _SvgLine(points[0], points[1])
    bend_to_channel = _SvgLine(points[1], points[2])
    assert _parallel(channel, terminal_to_bend)
    assert _perpendicular(channel, bend_to_channel)
    assert _perpendicular(terminal_to_bend, bend_to_channel)
    assert any(
        _distance(points[2], endpoint) <= 0.08
        for endpoint in (channel.first, channel.second)
    )
    assert all(_distance(first, second) > 0.08 for first, second in pairwise(points))
    return points


def _arrow_vector(
    group: ElementTree.Element,
    channel: _SvgLine,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return a triangular source arrow vector and its base midpoint."""

    arrow = _part(group, "source-arrow")
    points = _points(arrow, "polygon")
    assert len(points) == 3
    assert (
        abs(
            _cross(
                (points[1][0] - points[0][0], points[1][1] - points[0][1]),
                (points[2][0] - points[0][0], points[2][1] - points[0][1]),
            )
        )
        > 0.5
    )
    assert arrow.attrib.get("fill", "black").casefold() not in {
        "none",
        "transparent",
        "white",
        "#fff",
        "#ffffff",
    }
    assert float(arrow.attrib.get("fill-opacity", "1")) > 0.0

    base_candidates: list[
        tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    ] = []
    for tip_index in range(3):
        base = tuple(point for index, point in enumerate(points) if index != tip_index)
        assert len(base) == 2
        base_line = _SvgLine(base[0], base[1])
        if _parallel(channel, base_line):
            base_candidates.append((points[tip_index], base[0], base[1]))
    assert len(base_candidates) == 1

    tip, base_first, base_second = base_candidates[0]
    base_midpoint = (
        (base_first[0] + base_second[0]) / 2.0,
        (base_first[1] + base_second[1]) / 2.0,
    )
    arrow_vector = (
        tip[0] - base_midpoint[0],
        tip[1] - base_midpoint[1],
    )
    assert math.hypot(*arrow_vector) > 0.5
    assert abs(_dot(arrow_vector, channel.vector)) <= (
        math.hypot(*arrow_vector) * math.hypot(*channel.vector) * 1e-5
    )
    return arrow_vector, base_midpoint


def _css_block(stylesheet: str, class_name: str) -> str:
    """Return the declaration block for one simple class selector."""

    match = re.search(
        rf"\.{re.escape(class_name)}\s*\{{([^}}]*)\}}",
        stylesheet,
        re.DOTALL,
    )
    assert match is not None, f"missing .{class_name} CSS rule"
    return match.group(1)


def _css_number(stylesheet: str, class_name: str, property_name: str) -> float:
    """Read one numeric CSS property from a simple class rule."""

    block = _css_block(stylesheet, class_name)
    match = re.search(
        rf"{re.escape(property_name)}\s*:\s*(\d+(?:\.\d+)?)",
        block,
    )
    assert match is not None, f"missing {property_name} in .{class_name}"
    return float(match.group(1))


def _resolve_css_value(value: str, variables: dict[str, str]) -> str:
    """Resolve a single direct CSS custom-property reference."""

    stripped = value.strip().lower()
    match = re.fullmatch(r"var\((--[\w-]+)\)", stripped)
    if match is None:
        return stripped
    assert match.group(1) in variables
    return variables[match.group(1)].strip().lower()


def _is_achromatic_color(value: str) -> bool:
    """Return whether a CSS color carries no hue."""

    normalized = value.strip().lower()
    if normalized in {
        "black",
        "white",
        "gray",
        "grey",
        "none",
        "transparent",
        "currentcolor",
        "inherit",
    }:
        return True
    hex_match = _HEX_COLOR_RE.fullmatch(normalized)
    if hex_match is not None:
        digits = hex_match.group(1)
        if len(digits) == 3:
            red, green, blue = (int(character * 2, 16) for character in digits)
        else:
            red, green, blue = (
                int(digits[offset : offset + 2], 16) for offset in (0, 2, 4)
            )
        return red == green == blue
    rgb_match = _RGB_COLOR_RE.fullmatch(normalized)
    if rgb_match is not None:
        red, green, blue = (int(rgb_match.group(index)) for index in (1, 2, 3))
        return red == green == blue
    return False


def _assert_achromatic_svg(root: ElementTree.Element) -> None:
    """Assert that stylesheet and inline drawing colors are grayscale only."""

    style_text = "\n".join(
        element.text or "" for element in root.iter() if _tag(element) == "style"
    )
    variables = {name: value for name, value in _CSS_VARIABLE_RE.findall(style_text)}
    css_colors = [
        _resolve_css_value(value, variables)
        for value in _CSS_COLOR_DECL_RE.findall(style_text)
    ]
    inline_colors = [
        _resolve_css_value(element.attrib[property_name], variables)
        for element in root.iter()
        for property_name in ("stroke", "fill", "color")
        if property_name in element.attrib
    ]
    assert css_colors or inline_colors
    assert all(_is_achromatic_color(color) for color in (*css_colors, *inline_colors))


def _font_sizes_in_points(stylesheet: str) -> tuple[float, ...]:
    """Extract declared SVG font sizes and normalize pixels to points."""

    sizes: list[float] = []
    for declaration in _FONT_DECL_RE.findall(stylesheet):
        for raw_size, unit in _FONT_SIZE_RE.findall(declaration):
            size = float(raw_size)
            sizes.append(size if unit.lower() == "pt" else size * 0.75)
    return tuple(sizes)


def _viewbox(root: ElementTree.Element) -> tuple[float, float, float, float]:
    """Return the four SVG viewBox values."""

    values = tuple(float(value) for value in root.attrib["viewBox"].split())
    assert len(values) == 4
    return values


def _visible_coordinate_bounds(
    root: ElementTree.Element,
) -> tuple[float, float, float, float]:
    """Approximate bounds of visible primitives, excluding defs/background."""

    definitions = {
        id(descendant)
        for element in root.iter()
        if _tag(element) == "defs"
        for descendant in element.iter()
    }
    x_values: list[float] = []
    y_values: list[float] = []
    for element in root.iter():
        if id(element) in definitions:
            continue
        tag = _tag(element)
        if tag == "line":
            x_values.extend((float(element.attrib["x1"]), float(element.attrib["x2"])))
            y_values.extend((float(element.attrib["y1"]), float(element.attrib["y2"])))
        elif tag == "circle":
            center_x = float(element.attrib["cx"])
            center_y = float(element.attrib["cy"])
            radius = float(element.attrib["r"])
            x_values.extend((center_x - radius, center_x + radius))
            y_values.extend((center_y - radius, center_y + radius))
        elif tag in {"polyline", "polygon"}:
            numbers = [
                float(value) for value in _NUMBER_RE.findall(element.attrib["points"])
            ]
            x_values.extend(numbers[0::2])
            y_values.extend(numbers[1::2])
        elif tag == "path" and "d" in element.attrib:
            numbers = [
                float(value) for value in _NUMBER_RE.findall(element.attrib["d"])
            ]
            x_values.extend(numbers[0::2])
            y_values.extend(numbers[1::2])
        elif tag == "text" and "x" in element.attrib and "y" in element.attrib:
            text = "".join(element.itertext())
            center_x = float(element.attrib["x"])
            center_y = float(element.attrib["y"])
            text_width = max(4.0, len(text) * 5.0)
            anchor = element.attrib.get("text-anchor", "start")
            if anchor == "end":
                x_values.extend((center_x - text_width, center_x))
            elif anchor == "middle":
                x_values.extend(
                    (center_x - text_width / 2.0, center_x + text_width / 2.0)
                )
            else:
                x_values.extend((center_x, center_x + text_width))
            y_values.extend((center_y - 8.0, center_y + 3.0))
    assert x_values and y_values
    return min(x_values), min(y_values), max(x_values), max(y_values)


def _assert_tight_canvas(root: ElementTree.Element) -> None:
    """Assert that no editor-style gutters surround a finished schematic."""

    view_x, view_y, width, height = _viewbox(root)
    min_x, min_y, max_x, max_y = _visible_coordinate_bounds(root)
    gaps = (
        min_x - view_x,
        min_y - view_y,
        view_x + width - max_x,
        view_y + height - max_y,
    )
    limits = (
        max(18.0, width * 0.15),
        max(18.0, height * 0.15),
        max(18.0, width * 0.15),
        max(18.0, height * 0.15),
    )
    assert all(gap >= -0.5 for gap in gaps), "visible geometry is clipped"
    assert all(gap <= limit for gap, limit in zip(gaps, limits, strict=True))


def _crossing_problem() -> SchematicProblem:
    """Build a minimal problem used to isolate connection glyphs."""

    primitive = Primitive(
        name="M1",
        kind=DeviceKind.NMOS,
        model="nfet",
        pins=(
            PrimitivePin("d", "N1"),
            PrimitivePin("g", "N2"),
            PrimitivePin("s", "N1"),
            PrimitivePin("b", "B"),
        ),
    )
    return SchematicProblem(
        cell_name="CROSSING",
        ports=(),
        primitives=(primitive,),
        nets=(
            DrawingNet("N1", NetRole.SIGNAL, False),
            DrawingNet("N2", NetRole.SIGNAL, False),
            DrawingNet("B", NetRole.GROUND, False),
        ),
    )


def test_default_renderer_is_ieee_publication_skin() -> None:
    """The user-facing default must be the publication renderer, not debug UI."""

    renderer = SvgRenderer()

    assert isinstance(renderer.skin, IeeeSkin)
    assert isinstance(renderer.skin.metrics, SkinMetrics)
    assert renderer.skin.name == "ieee"
    assert renderer.skin.metrics.show_metadata is False
    assert renderer.skin.metrics.header_height == 0.0
    assert renderer.skin.metrics.bounds_padding <= 1
    assert renderer.skin.metrics.margin <= 18.0


@pytest.mark.parametrize(
    "fixture",
    ("pipeline_inv_x1.cdl", "pipeline_nand2_x1.cdl", "pipeline_tg_x1.cdl"),
)
def test_ieee_final_svg_is_chromeless_monochrome_vector_art(fixture: str) -> None:
    """Final paper figures contain circuit ink only, never editor chrome."""

    state, root = _render_fixture(fixture)
    visible_text = " ".join(text.strip() for text in root.itertext() if text.strip())

    assert root.attrib["data-skin"] == "ieee"
    assert root.attrib["data-stage"] == DrawingStage.TIDY.value
    assert not _elements_with_class(root, "title")
    assert not _elements_with_class(root, "subtitle")
    assert not _elements_with_class(root, "partition")
    assert not _elements_with_class(root, "partition-label")
    assert "stage:" not in visible_text.lower()
    assert "algorithm:" not in visible_text.lower()
    assert state.problem.cell_name not in visible_text
    assert not [element for element in root.iter() if _tag(element) == "image"]
    assert not [element for element in root.iter() if _tag(element) == "filter"]
    assert not [
        element
        for element in root.iter()
        if _tag(element) == "rect"
        and element.attrib.get("stroke", "none").lower() != "none"
    ]
    _assert_achromatic_svg(root)
    _assert_tight_canvas(root)


def test_ieee_typography_and_line_weights_survive_column_scaling() -> None:
    """Text and line art follow IEEE's small-column figure conventions."""

    skin = IeeeSkin()
    stylesheet = skin.stylesheet()
    normalized_stylesheet = stylesheet.casefold()
    font_sizes = _font_sizes_in_points(stylesheet)
    device_width = _css_number(stylesheet, "device-line", "stroke-width")
    wire_width = _css_number(stylesheet, "wire", "stroke-width")

    assert (
        "arial" in normalized_stylesheet or "times new roman" in normalized_stylesheet
    )
    assert "ui-" not in normalized_stylesheet
    assert "monospace" not in normalized_stylesheet
    assert font_sizes
    assert all(7.0 <= size <= 9.0 for size in font_sizes)
    # Unitless SVG widths are CSS px: 1 px = 0.75 pt at 96 dpi.
    assert 0.5 <= device_width * 0.75 <= 1.0
    assert 0.5 <= wire_width * 0.75 <= 1.0
    assert abs(device_width - wire_width) <= 0.2
    wire_colors = {
        skin.wire_color(role)
        for role in (NetRole.SIGNAL, NetRole.POWER, NetRole.GROUND)
    }
    assert len(wire_colors) == 1
    assert _is_achromatic_color(next(iter(wire_colors)))


def test_ieee_mos_matches_compact_rail_bend_and_source_arrow_grammar() -> None:
    """Normal MOS glyphs match compact IC-paper transistor conventions."""

    _, root = _render_fixture("pipeline_inv_x1.cdl")
    groups = {
        kind: _only(_elements_with_attribute(root, "data-kind", kind))
        for kind in (DeviceKind.PMOS.value, DeviceKind.NMOS.value)
    }

    for kind, group in groups.items():
        channel = _line(_part(group, "channel"))
        gate = _line(_part(group, "gate"))
        gate_lead = _line(_part(group, "gate-lead"))
        drain_points = _folded_terminal_lead(group, "drain-lead", ".d", channel)
        source_points = _folded_terminal_lead(group, "source-lead", ".s", channel)

        assert _parallel(channel, gate)
        assert _perpendicular(gate, gate_lead)
        assert not _touches(channel, gate_lead)
        channel_length = math.hypot(*channel.vector)
        gate_spacing = _parallel_distance(channel, gate)
        assert channel_length * 0.12 <= gate_spacing <= channel_length * 0.55
        assert {
            min(
                (channel.first, channel.second),
                key=lambda endpoint: _distance(endpoint, drain_points[-1]),
            ),
            min(
                (channel.first, channel.second),
                key=lambda endpoint: _distance(endpoint, source_points[-1]),
            ),
        } == {channel.first, channel.second}
        assert not _elements_with_attribute(group, "data-symbol-part", "body-plate")
        assert not _elements_with_attribute(group, "data-symbol-part", "body-lead")
        assert not _elements_with_attribute(group, "data-symbol-part", "gate-bubble")

        arrow_vector, arrow_base = _arrow_vector(group, channel)
        toward_channel = (
            channel.midpoint[0] - arrow_base[0],
            channel.midpoint[1] - arrow_base[1],
        )
        direction = _dot(arrow_vector, toward_channel)
        assert direction > 0.0 if kind == DeviceKind.PMOS.value else direction < 0.0


def test_ieee_explicit_bulk_uses_a_body_plate_and_body_lead() -> None:
    """A non-implicit body connection is drawn as MOS body geometry."""

    _, root = _render_fixture("pipeline_explicit_body_inv.cdl")
    groups = [
        element
        for element in root.iter()
        if element.attrib.get("data-kind")
        in {DeviceKind.PMOS.value, DeviceKind.NMOS.value}
    ]

    assert len(groups) == 2
    for group in groups:
        channel = _line(_part(group, "channel"))
        body_plate = _line(_part(group, "body-plate"))
        body_lead_element = _part(group, "body-lead")
        body_lead = _line(body_lead_element)

        assert _parallel(channel, body_plate)
        assert _perpendicular(body_plate, body_lead)
        assert _touches(body_plate, body_lead)
        assert body_lead_element.attrib["data-terminal"].endswith(".b")


def test_ieee_rotated_transmission_gate_preserves_mos_visual_grammar() -> None:
    """Rotation applies to the gate, bent leads, and source arrow together."""

    state, root = _render_fixture("pipeline_tg_x1.cdl")
    _, inverter = _render_fixture("pipeline_inv_x1.cdl")
    groups = {
        kind: _only(_elements_with_attribute(root, "data-kind", kind))
        for kind in (DeviceKind.PMOS.value, DeviceKind.NMOS.value)
    }

    placements_by_kind = {
        state.problem.primitive(placement.device).kind: placement
        for placement in state.placements
    }
    pmos_placement = placements_by_kind[DeviceKind.PMOS]
    nmos_placement = placements_by_kind[DeviceKind.NMOS]
    pmos = state.problem.primitive(pmos_placement.device)
    nmos = state.problem.primitive(nmos_placement.device)
    pair_axis = (pmos_placement.center.y + nmos_placement.center.y) / 2.0
    pmos_gate = terminal_point(pmos, pmos_placement, "g")
    nmos_gate = terminal_point(nmos, nmos_placement, "g")
    assert pmos_gate.y < pair_axis < nmos_gate.y

    def endpoints(
        primitive: Primitive,
        placement: DevicePlacement,
    ) -> tuple[tuple[int, str], tuple[int, str]]:
        ordered = sorted(
            (
                terminal_point(primitive, placement, terminal).x,
                primitive.net_for(terminal),
            )
            for terminal in ("d", "s")
        )
        assert len(ordered) == 2
        return ordered[0], ordered[1]

    # Complementary devices face one another, while corresponding left/right
    # channel endpoints remain electrically and geometrically aligned.
    assert endpoints(pmos, pmos_placement) == endpoints(nmos, nmos_placement)

    for kind, group in groups.items():
        expected_orientations = (
            {"rotate_90", "mirror_rotate_270"}
            if kind == DeviceKind.PMOS.value
            else {"mirror_rotate_90", "rotate_270"}
        )
        assert group.attrib["data-orientation"] in expected_orientations
        channel = _line(_part(group, "channel"))
        gate = _line(_part(group, "gate"))
        gate_lead = _line(_part(group, "gate-lead"))
        normal_group = _only(_elements_with_attribute(inverter, "data-kind", kind))
        normal_channel = _line(_part(normal_group, "channel"))

        assert normal_channel.first[0] == pytest.approx(normal_channel.second[0])
        assert channel.first[1] == pytest.approx(channel.second[1])
        assert gate.first[1] == pytest.approx(gate.second[1])
        assert gate_lead.first[0] == pytest.approx(gate_lead.second[0])
        assert _parallel(channel, gate)
        assert _perpendicular(gate, gate_lead)
        drain_points = _folded_terminal_lead(group, "drain-lead", ".d", channel)
        source_points = _folded_terminal_lead(group, "source-lead", ".s", channel)
        assert drain_points[0][1] != pytest.approx(drain_points[-1][1])
        assert source_points[0][1] != pytest.approx(source_points[-1][1])
        assert not _elements_with_attribute(group, "data-symbol-part", "gate-bubble")

        arrow_vector, arrow_base = _arrow_vector(group, channel)
        toward_channel = (
            channel.midpoint[0] - arrow_base[0],
            channel.midpoint[1] - arrow_base[1],
        )
        direction = _dot(arrow_vector, toward_channel)
        assert direction > 0.0 if kind == DeviceKind.PMOS.value else direction < 0.0


def test_ieee_dff_remains_readable_at_double_column_width() -> None:
    """Compound motif pitch keeps a 14-MOS DFF publication-scale readable."""

    state, root = _render_fixture("generic_cells__dffq_x1.cdl")
    _view_x, _view_y, width, height = _viewbox(root)
    mos_groups = [
        element
        for element in root.iter()
        if element.attrib.get("data-kind")
        in {DeviceKind.PMOS.value, DeviceKind.NMOS.value}
    ]

    assert width <= 800.0
    assert width / height <= 2.5
    assert len(mos_groups) == 14
    assert all(
        len(_elements_with_attribute(group, "data-symbol-part", "source-arrow")) == 1
        for group in mos_groups
    )
    crossing_component = next(
        component
        for component in evaluate_routing(state).components
        if component.name == "crossings"
    )
    # Each compact latch uses the same pair of crossings below the data lane;
    # publication output adds no gap overlay.
    assert crossing_component.evidence == (
        "crossings=4, latch=4, unrelated=0, data_lane=0"
    )
    assert not _elements_with_attribute(root, "data-crossing", "jump")
    assert not _elements_with_class(root, "crossover-mask")


def test_ieee_ports_use_signal_pin_supply_arrow_and_ground_symbol() -> None:
    """External nets use schematic port glyphs instead of colored UI nodes."""

    _, inverter = _render_fixture("pipeline_inv_x1.cdl")
    _, diode = _render_fixture("pipeline_diode_x1.cdl")
    power = _only(_elements_with_attribute(inverter, "data-port-kind", "power"))
    ground = _only(_elements_with_attribute(inverter, "data-port-kind", "ground"))
    signals = _elements_with_attribute(diode, "data-port-kind", "signal")

    assert "VDD" in "".join(power.itertext())
    assert (
        _only(_elements_with_attribute(power, "data-symbol-part", "supply-arrow"))
        is not None
    )
    assert not [element for element in power.iter() if _tag(element) == "circle"]

    assert ground.attrib["data-net"] == "VSS"
    assert "VSS" not in "".join(ground.itertext())
    ground_bars = _elements_with_attribute(ground, "data-symbol-part", "ground-bar")
    assert len(ground_bars) == 3
    bar_widths = sorted(
        (abs(float(bar.attrib["x2"]) - float(bar.attrib["x1"])) for bar in ground_bars),
        reverse=True,
    )
    assert bar_widths[0] > bar_widths[1] > bar_widths[2] > 0.0
    assert not [element for element in ground.iter() if _tag(element) == "circle"]

    assert len(signals) == 2
    assert {"A", "C"} == {"".join(signal.itertext()).strip() for signal in signals}
    for signal in signals:
        assert [element for element in signal.iter() if _tag(element) == "line"]
        assert [element for element in signal.iter() if _tag(element) == "text"]
        assert not [element for element in signal.iter() if _tag(element) == "circle"]


def test_ieee_virtual_net_labels_do_not_add_fake_junction_dots() -> None:
    """A local signal name is a text/stub convention, not a connection dot."""

    _, root = _render_fixture("pipeline_tg_x1.cdl")
    label_groups = _elements_with_class(root, "net-label-group")

    assert {group.attrib["data-label"] for group in label_groups} >= {"EN", "ENB"}
    for group in label_groups:
        assert [element for element in group.iter() if _tag(element) == "text"]
        assert not [element for element in group.iter() if _tag(element) == "circle"]


def test_ieee_bottom_labels_clear_their_own_stubs() -> None:
    """A downward label uses glyph clearance, not a three-pixel baseline shift."""

    _, root = _render_fixture("pipeline_dual_tg_mux_x1.cdl")
    bottom_gaps: dict[str, float] = {}
    for group in _elements_with_class(root, "net-label-group"):
        line = _only([element for element in group.iter() if _tag(element) == "line"])
        text = _only([element for element in group.iter() if _tag(element) == "text"])
        start_y = float(line.attrib["y1"])
        end_y = float(line.attrib["y2"])
        if end_y <= start_y:
            continue
        bottom_gaps[group.attrib["data-label"]] = float(text.attrib["y"]) - end_y

    assert set(bottom_gaps) == {"S0", "S0B", "S1", "S1B"}
    assert all(gap >= 10.0 for gap in bottom_gaps.values())


def test_ieee_crossing_is_plain_wire_ink_while_junction_is_a_dot() -> None:
    """Publication crossings add no gap or jump; same-net contacts use a dot."""

    state = SchematicState(
        problem=_crossing_problem(),
        stage=DrawingStage.TIDY,
        algorithm="ieee-crossing",
        placements=(DevicePlacement("M1", GridPoint(5, 5)),),
        ports=(PortPlacement("N1", GridPoint(-2, 0), PortSide.LEFT),),
        routes=(
            NetRoute(
                net="N1",
                paths=(
                    WirePath((GridPoint(-2, 0), GridPoint(2, 0))),
                    WirePath((GridPoint(1, 0), GridPoint(1, 1))),
                ),
                junctions=(GridPoint(1, 0),),
            ),
            NetRoute(
                net="N2",
                paths=(WirePath((GridPoint(0, -2), GridPoint(0, 2))),),
            ),
        ),
    )
    root = ElementTree.fromstring(SvgRenderer().render(state))
    junction = _only(_elements_with_attribute(root, "data-connection", "junction"))

    assert not _elements_with_attribute(root, "data-crossing", "jump")
    assert not _elements_with_class(root, "crossover-mask")
    assert _tag(junction) == "circle"
    assert float(junction.attrib["r"]) <= 2.2
    assert len(_elements_with_class(root, "wire")) == 3
    _assert_achromatic_svg(root)

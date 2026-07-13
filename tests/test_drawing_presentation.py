from __future__ import annotations

from xml.etree import ElementTree

import pytest

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing import (
    DIAGNOSTIC_RULES,
    ClassicSkin,
    CrossingPolicy,
    DebugSkin,
    DevicePlacement,
    DrawingNet,
    DrawingStage,
    GridPoint,
    NetLabel,
    NetRoute,
    Orientation,
    PortPlacement,
    PortSide,
    Primitive,
    PrimitivePin,
    SchematicProblem,
    SchematicState,
    SvgRenderer,
    SvgTransform,
    WirePath,
    presentation_conflicts,
    state_from_dict,
    state_to_dict,
    terminal_point,
)


class _RecordingPresentationSkin(ClassicSkin):
    """Classic-compatible skin that records presentation primitive dispatch."""

    allow_crossovers = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def render_crossover(
        self,
        point: GridPoint,
        horizontal_net: str,
        horizontal_role: NetRole,
        vertical_net: str,
        vertical_role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        self.calls.append("crossover")
        return super().render_crossover(
            point,
            horizontal_net,
            horizontal_role,
            vertical_net,
            vertical_role,
            transform,
        )

    def render_junction(
        self,
        net: str,
        role: NetRole,
        point: GridPoint,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        self.calls.append("junction")
        return super().render_junction(net, role, point, transform)

    def render_net_label(
        self,
        net: str,
        index: int,
        label: NetLabel,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        self.calls.append("net-label")
        return super().render_net_label(net, index, label, role, transform)

    def render_port(
        self,
        port: PortPlacement,
        role: NetRole,
        transform: SvgTransform,
    ) -> tuple[str, ...]:
        self.calls.append("port")
        return super().render_port(port, role, transform)


def _mos(name: str = "M1") -> Primitive:
    return Primitive(
        name=name,
        kind=DeviceKind.NMOS,
        model="nfet",
        pins=(
            PrimitivePin("d", "N1"),
            PrimitivePin("g", "N2"),
            PrimitivePin("s", "N1"),
            PrimitivePin("b", "B"),
        ),
    )


def _problem(*, ports: tuple[str, ...] = ()) -> SchematicProblem:
    return SchematicProblem(
        cell_name="PRESENTATION",
        ports=ports,
        primitives=(_mos(),),
        nets=(
            DrawingNet("N1", NetRole.SIGNAL, "N1" in ports),
            DrawingNet("N2", NetRole.SIGNAL, "N2" in ports),
            DrawingNet("B", NetRole.GROUND, "B" in ports),
            DrawingNet("SIG", NetRole.SIGNAL, "SIG" in ports),
        ),
    )


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (
            Orientation.NORMAL,
            {"g": (9, 10), "b": (11, 10), "d": (10, 9), "s": (10, 11)},
        ),
        (
            Orientation.FLIP_VERTICAL,
            {"g": (9, 10), "b": (11, 10), "d": (10, 11), "s": (10, 9)},
        ),
        (
            Orientation.MIRROR_HORIZONTAL,
            {"g": (11, 10), "b": (9, 10), "d": (10, 9), "s": (10, 11)},
        ),
        (
            Orientation.ROTATE_90,
            {"g": (10, 9), "b": (10, 11), "d": (11, 10), "s": (9, 10)},
        ),
        (
            Orientation.ROTATE_180,
            {"g": (11, 10), "b": (9, 10), "d": (10, 11), "s": (10, 9)},
        ),
        (
            Orientation.ROTATE_270,
            {"g": (10, 11), "b": (10, 9), "d": (9, 10), "s": (11, 10)},
        ),
        (
            Orientation.MIRROR_ROTATE_90,
            {"g": (10, 11), "b": (10, 9), "d": (11, 10), "s": (9, 10)},
        ),
        (
            Orientation.MIRROR_ROTATE_270,
            {"g": (10, 9), "b": (10, 11), "d": (9, 10), "s": (11, 10)},
        ),
    ],
)
def test_mos_terminal_anchors_follow_orientation(
    orientation: Orientation,
    expected: dict[str, tuple[int, int]],
) -> None:
    primitive = _mos()
    placement = DevicePlacement("M1", GridPoint(10, 10), orientation)

    actual = {
        terminal: terminal_point(primitive, placement, terminal)
        for terminal in ("g", "b", "d", "s")
    }

    assert actual == {
        terminal: GridPoint(*point) for terminal, point in expected.items()
    }


def test_diode_terminal_anchors_rotate_with_symbol() -> None:
    diode = Primitive(
        name="D1",
        kind=DeviceKind.DIODE,
        model="dio",
        pins=(PrimitivePin("a", "N1"), PrimitivePin("c", "N2")),
    )
    placement = DevicePlacement("D1", GridPoint(4, 5), Orientation.ROTATE_90)

    assert terminal_point(diode, placement, "a") == GridPoint(4, 4)
    assert terminal_point(diode, placement, "c") == GridPoint(4, 6)


def test_label_hidden_terminal_and_rotation_json_round_trip() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.TIDY,
        algorithm="presentation",
        placements=(DevicePlacement("M1", GridPoint(2, 2), Orientation.ROTATE_270),),
        routes=(
            NetRoute(
                net="B",
                paths=(),
                labels=(
                    NetLabel(GridPoint(2, 1), "BULK_BIAS", PortSide.TOP),
                    NetLabel(GridPoint(7, 1), "BULK_BIAS", PortSide.LEFT),
                ),
                hidden_terminals=("M1.b",),
            ),
        ),
    )

    restored = state_from_dict(state_to_dict(state))

    assert restored == state
    assert restored.routes[0].labels[0].side == PortSide.TOP
    assert restored.routes[0].hidden_terminals == ("M1.b",)


def test_presentation_conflicts_cover_text_symbol_wire_and_stub_geometry() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.TIDY,
        algorithm="collision-matrix",
        placements=(DevicePlacement("M1", GridPoint(5, 5)),),
        routes=(
            NetRoute(
                net="N1",
                paths=(WirePath((GridPoint(5, 5), GridPoint(9, 5))),),
                labels=(NetLabel(GridPoint(5, 5), "N1_LONG", PortSide.RIGHT),),
            ),
            NetRoute(
                net="N2",
                paths=(),
                labels=(NetLabel(GridPoint(6, 5), "N2", PortSide.BOTTOM),),
            ),
        ),
    )

    report = presentation_conflicts(state)

    assert report.text_text == 1
    assert report.text_symbol == 1
    assert report.text_wire == 1
    assert report.text_stub == 1
    assert report.total == 4


def test_publication_svg_leaves_different_net_crossing_as_plain_wires() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.TIDY,
        algorithm="presentation",
        placements=(DevicePlacement("M1", GridPoint(5, 5)),),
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

    svg = SvgRenderer().render(state)

    assert 'data-connection="junction"' in svg
    assert 'data-crossing="jump"' not in svg
    assert "data-over-net=" not in svg
    assert 'class="crossover-mask"' not in svg
    assert svg.count('class="wire"') == 3


def test_diagnostic_svg_marks_different_net_crossing_explicitly() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.ROUTE,
        algorithm="diagnostic-crossing",
        placements=(DevicePlacement("M1", GridPoint(5, 5)),),
        routes=(
            NetRoute(
                net="N1",
                paths=(WirePath((GridPoint(-2, 0), GridPoint(2, 0))),),
            ),
            NetRoute(
                net="N2",
                paths=(WirePath((GridPoint(0, -2), GridPoint(0, 2))),),
            ),
        ),
    )

    assert DIAGNOSTIC_RULES.crossing_policy == CrossingPolicy.EXPLICIT
    svg = SvgRenderer(skin=DebugSkin()).render(state)

    assert 'data-crossing="jump"' in svg
    assert 'data-over-net="N2"' in svg
    assert 'class="crossover-mask"' in svg


def test_renderer_delegates_all_presentation_primitives_to_skin() -> None:
    skin = _RecordingPresentationSkin()
    state = SchematicState(
        problem=_problem(ports=("SIG",)),
        stage=DrawingStage.TIDY,
        algorithm="skin-dispatch",
        placements=(DevicePlacement("M1", GridPoint(5, 5)),),
        ports=(PortPlacement("SIG", GridPoint(-3, 3), PortSide.LEFT),),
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
            NetRoute(
                net="SIG",
                paths=(),
                labels=(NetLabel(GridPoint(3, 3), "SIG", PortSide.RIGHT),),
            ),
        ),
    )

    SvgRenderer(skin=skin).render(state)

    assert skin.calls == ["crossover", "net-label", "junction", "port"]


def test_svg_does_not_call_an_ambiguous_t_contact_a_clean_crossover() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.ROUTE,
        algorithm="invalid-crossing",
        placements=(DevicePlacement("M1", GridPoint(10, 10)),),
        routes=(
            NetRoute(
                net="N1",
                paths=(
                    WirePath((GridPoint(-2, 0), GridPoint(2, 0))),
                    WirePath((GridPoint(0, 0), GridPoint(0, 1))),
                ),
                junctions=(GridPoint(0, 0),),
            ),
            NetRoute(
                net="N2",
                paths=(WirePath((GridPoint(0, -2), GridPoint(0, 2))),),
            ),
        ),
    )

    svg = SvgRenderer().render(state)

    assert 'data-connection="junction"' in svg
    assert 'data-crossing="jump"' not in svg


def test_invalid_diagonal_route_remains_renderable_as_diagnostic_geometry() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.ROUTE,
        algorithm="invalid-diagonal",
        placements=(DevicePlacement("M1", GridPoint(10, 10)),),
        routes=(
            NetRoute(
                net="N1",
                paths=(WirePath((GridPoint(0, 0), GridPoint(4, 4))),),
            ),
        ),
    )

    svg = SvgRenderer().render(state)

    assert 'data-net="N1"' in svg
    assert 'data-crossing="jump"' not in svg


def test_unknown_route_remains_renderable_for_failed_plugin_diagnostics() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.ROUTE,
        algorithm="invalid-extra-route",
        placements=(DevicePlacement("M1", GridPoint(10, 10)),),
        routes=(
            NetRoute(
                net="GHOST",
                paths=(WirePath((GridPoint(0, 0), GridPoint(2, 0))),),
            ),
        ),
    )

    svg = SvgRenderer().render(state)

    assert 'data-net="GHOST"' in svg


def test_svg_renders_signal_labels_hides_bulk_and_deduplicates_port_label() -> None:
    state = SchematicState(
        problem=_problem(ports=("SIG",)),
        stage=DrawingStage.TIDY,
        algorithm="presentation",
        placements=(DevicePlacement("M1", GridPoint(2, 2)),),
        ports=(PortPlacement("SIG", GridPoint(-1, 2), PortSide.LEFT),),
        routes=(
            NetRoute(
                net="B",
                paths=(),
                hidden_terminals=("M1.b",),
            ),
            NetRoute(
                net="N2",
                paths=(),
                labels=(NetLabel(GridPoint(3, 2), "LOCAL_CONTROL"),),
            ),
            NetRoute(
                net="SIG",
                paths=(),
                labels=(NetLabel(GridPoint(-1, 2), "SIG", PortSide.LEFT),),
            ),
        ),
    )

    svg = SvgRenderer().render(state)

    assert 'data-label="LOCAL_CONTROL"' in svg
    assert ">LOCAL_CONTROL</text>" in svg
    assert "BULK_BIAS" not in svg
    assert 'data-terminal="M1.b"' not in svg
    assert 'data-terminal="M1.g"' in svg
    assert 'data-label="SIG"' not in svg
    assert svg.count(">SIG</text>") == 1


def test_classic_skin_rotates_mos_geometry_with_orientation() -> None:
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.TIDY,
        algorithm="presentation",
        placements=(DevicePlacement("M1", GridPoint(2, 2), Orientation.ROTATE_90),),
    )

    root = ElementTree.fromstring(SvgRenderer().render(state))
    gate_line = next(
        element
        for element in root.iter()
        if element.attrib.get("data-terminal") == "M1.g"
    )

    # ROTATE_90 moves the gate anchor above the device center, so its tagged
    # lead is vertical rather than the normal left-to-right lead.
    assert float(gate_line.attrib["x1"]) == pytest.approx(float(gate_line.attrib["x2"]))
    assert float(gate_line.attrib["y1"]) < float(gate_line.attrib["y2"])
    assert root.find(".//*[@data-orientation='rotate_90']") is not None


def test_long_net_label_expands_visible_canvas_instead_of_being_clipped() -> None:
    long_name = "VERY_LONG_GLOBAL_CONTROL_LABEL_" * 2
    state = SchematicState(
        problem=_problem(),
        stage=DrawingStage.TIDY,
        algorithm="presentation",
        placements=(DevicePlacement("M1", GridPoint(2, 2)),),
        routes=(
            NetRoute(
                net="SIG",
                paths=(),
                labels=(NetLabel(GridPoint(3, 2), long_name, PortSide.RIGHT),),
            ),
        ),
    )

    root = ElementTree.fromstring(SvgRenderer().render(state))

    assert float(root.attrib["width"]) >= 500

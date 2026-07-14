"""Topology, symmetry, and routing regressions for parallel TG-mux banks."""

from __future__ import annotations

from dataclasses import replace

from beauty_sch.drawing import (
    IEEE_PUBLICATION_RULES,
    DrawingRuleId,
    GridPoint,
    NetRoute,
    Orientation,
    OrthogonalTidier,
    PipelineConfig,
    PortSide,
    SchematicState,
    StageContext,
    StageEvent,
    draw_subckt,
    evaluate_partition,
    evaluate_routing,
    presentation_conflicts,
    terminal_point,
)
from tests.test_drawing_pipeline import _subckt


def _route(state: SchematicState, net: str) -> NetRoute:
    """Return one named route from a complete state."""

    return next(route for route in state.routes if route.net == net)


def _translated(points: set[GridPoint], dy: int) -> set[GridPoint]:
    """Translate a point set vertically by one lane stride."""

    return {GridPoint(point.x, point.y + dy) for point in points}


def _route_points(route: NetRoute) -> set[GridPoint]:
    """Return route polyline vertices without depending on path ordering."""

    return {point for path in route.paths for point in path.points}


def test_dual_tg_mux_partition_keeps_complete_lanes_atomic() -> None:
    result = draw_subckt(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    state = result.snapshots[1].state

    assert dict(state.annotations)["partition_style"] == "parallel-tg-mux"
    assert {part.name: set(part.members) for part in state.partitions} == {
        "shared_data_logic": {
            "MPNAND_A",
            "MPNAND_B",
            "MNNAND_A",
            "MNNAND_B",
            "MPNOR_A",
            "MPNOR_B",
            "MNNOR_A",
            "MNNOR_B",
        },
        "mux_lane_0": {
            "MPSEL0",
            "MNSEL0",
            "MPTG0_H",
            "MNTG0_H",
            "MPTG0_L",
            "MNTG0_L",
            "MPOUT0",
            "MNOUT0",
        },
        "mux_lane_1": {
            "MPSEL1",
            "MNSEL1",
            "MPTG1_H",
            "MNTG1_H",
            "MPTG1_L",
            "MNTG1_L",
            "MPOUT1",
            "MNOUT1",
        },
    }
    report = evaluate_partition(state)
    semantic_split = next(
        component
        for component in report.components
        if component.name == "semantic_split"
    )
    assert report.hard_violations == ()
    assert semantic_split.value == 0.0


def test_dual_tg_mux_uses_one_translated_lane_template() -> None:
    result = draw_subckt(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    state = result.snapshots[2].state

    assert result.snapshots[2].algorithm == "topology"
    assert dict(state.annotations)["placement_template"] == "tg-mux-bank"
    lane_pairs = (
        ("MPSEL0", "MPSEL1"),
        ("MNSEL0", "MNSEL1"),
        ("MPTG0_H", "MPTG1_H"),
        ("MNTG0_H", "MNTG1_H"),
        ("MPTG0_L", "MPTG1_L"),
        ("MNTG0_L", "MNTG1_L"),
        ("MPOUT0", "MPOUT1"),
        ("MNOUT0", "MNOUT1"),
    )
    deltas = {
        (
            state.placement(right).center.x - state.placement(left).center.x,
            state.placement(right).center.y - state.placement(left).center.y,
        )
        for left, right in lane_pairs
    }
    assert deltas == {(0, 15)}
    assert all(
        state.placement(left).orientation == state.placement(right).orientation
        for left, right in lane_pairs
    )

    horizontal = {
        Orientation.ROTATE_90,
        Orientation.ROTATE_270,
        Orientation.MIRROR_ROTATE_90,
        Orientation.MIRROR_ROTATE_270,
    }
    for lane in ("0", "1"):
        for suffix in ("H", "L"):
            pmos = state.placement(f"MPTG{lane}_{suffix}")
            nmos = state.placement(f"MNTG{lane}_{suffix}")
            assert pmos.center.x == nmos.center.x
            assert pmos.center.y < nmos.center.y
            assert pmos.orientation in horizontal
            assert nmos.orientation in horizontal
        assert (
            state.placement(f"MPSEL{lane}").center.x
            < state.placement(f"MPTG{lane}_H").center.x
            < state.placement(f"MPOUT{lane}").center.x
        )

    source_devices = {
        "MPNAND_A",
        "MPNAND_B",
        "MNNAND_A",
        "MNNAND_B",
        "MPNOR_A",
        "MPNOR_B",
        "MNNOR_A",
        "MNNOR_B",
    }
    assert max(state.placement(name).center.x for name in source_devices) < min(
        state.placement("MPSEL0").center.x,
        state.placement("MPSEL1").center.x,
    )


def test_dual_tg_mux_routes_local_state_physically_and_shared_nets_by_label() -> None:
    result = draw_subckt(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    state = result.final_state
    report = evaluate_routing(state)

    assert result.quality.electrical_status == "PASS"
    assert result.quality.hard_violations == ()
    assert presentation_conflicts(state).total == 0
    crossings = next(
        component for component in report.components if component.name == "crossings"
    )
    assert crossings.value == 0.0
    assert "unrelated=0" in crossings.evidence

    for net in ("NAND_AB", "NOR_AB"):
        route = _route(state, net)
        assert route.paths
        assert len(route.labels) == 3
        assert {label.text for label in route.labels} == {net}
        source_label = min(route.labels, key=lambda label: label.point.x)
        lane_labels = tuple(
            label for label in route.labels if label is not source_label
        )
        assert source_label.side == PortSide.RIGHT
        assert {label.side for label in lane_labels} == {PortSide.LEFT}
    for net in ("MUX0", "MUX1", "Y0", "Y1"):
        route = _route(state, net)
        assert route.paths
        assert route.labels == ()
        assert route.hidden_terminals == ()
    for net in ("S0", "S0B", "S1", "S1B"):
        route = _route(state, net)
        assert route.paths
        assert len(route.labels) == 3
        assert {label.text for label in route.labels} == {net}
    for net in ("A", "B"):
        route = _route(state, net)
        assert route.paths == ()
        assert len(route.labels) == 5
        assert {label.side for label in route.labels} == {PortSide.LEFT}

    for select, select_bar in (("S0", "S0B"), ("S1", "S1B")):
        select_labels = _route(state, select).labels
        select_bar_labels = _route(state, select_bar).labels
        assert min(select_labels, key=lambda label: label.point.x).side == PortSide.LEFT
        assert (
            min(select_bar_labels, key=lambda label: label.point.x).side
            == PortSide.RIGHT
        )
        assert {label.side for label in select_labels[1:]} == {
            PortSide.TOP,
            PortSide.BOTTOM,
        }
        assert {label.side for label in select_bar_labels[1:]} == {
            PortSide.TOP,
            PortSide.BOTTOM,
        }

    expected_port_sides = {
        "A": PortSide.LEFT,
        "B": PortSide.LEFT,
        "S0": PortSide.LEFT,
        "S1": PortSide.LEFT,
        "Y0": PortSide.RIGHT,
        "Y1": PortSide.RIGHT,
        "VDD": PortSide.TOP,
        "VSS": PortSide.BOTTOM,
    }
    assert {port.net: port.side for port in state.ports} == expected_port_sides

    lane_stride = 15
    for first, second in (
        ("S0", "S1"),
        ("S0B", "S1B"),
        ("MUX0", "MUX1"),
        ("Y0", "Y1"),
    ):
        first_route = _route(state, first)
        second_route = _route(state, second)
        assert _translated(_route_points(first_route), lane_stride) == _route_points(
            second_route
        )
        assert _translated(
            {label.point for label in first_route.labels},
            lane_stride,
        ) == {label.point for label in second_route.labels}


def test_conditioned_mux_sources_form_compact_recursive_chains() -> None:
    result = draw_subckt(_subckt("pipeline_conditioned_dual_tg_mux_x1.cdl"))
    state = result.final_state
    report = evaluate_routing(state)

    assert result.snapshots[2].algorithm == "topology"
    assert dict(state.annotations)["placement_template"] == "tg-mux-bank"
    assert result.quality.electrical_status == "PASS"
    assert result.quality.hard_violations == ()
    assert presentation_conflicts(state).total == 0
    crossings = next(
        component for component in report.components if component.name == "crossings"
    )
    assert crossings.value == 0.0
    for net in ("NAND_AB", "NOR_AB"):
        route = _route(state, net)
        assert route.paths
        assert route.labels == ()
    for net in ("AND_AB", "OR_AB"):
        route = _route(state, net)
        assert route.paths
        assert len(route.labels) == 3


def test_four_input_tg_mux_uses_a_physical_tree_and_semantic_controls() -> None:
    result = draw_subckt(_subckt("pipeline_tg_mux_tree4_x1.cdl"))
    placed = result.snapshots[2].state
    final = result.final_state
    report = evaluate_routing(final)

    assert result.snapshots[2].algorithm == "topology"
    assert dict(placed.annotations)["placement_template"] == "tg-mux-tree"
    assert result.quality.electrical_status == "PASS"
    assert result.quality.hard_violations == ()
    assert presentation_conflicts(final).total == 0
    crossings = next(
        component for component in report.components if component.name == "crossings"
    )
    assert crossings.value == 0.0
    assert "unrelated=0" in crossings.evidence

    for net in ("N_I0", "N_I1", "N_I2", "N_I3", "N_MUX0", "N_MUX1", "N_OUT"):
        route = _route(final, net)
        assert route.paths
        assert route.labels == ()
    assert {label.text for label in _route(final, "N_S0B").labels} == {"N_S0B"}
    assert {label.visible_text for label in _route(final, "N_S0B").labels} == {"S0B"}
    assert {label.text for label in _route(final, "N_S1B").labels} == {"N_S1B"}
    assert {label.visible_text for label in _route(final, "N_S1B").labels} == {"S1B"}

    control_devices = ("MP_S0B", "MN_S0B", "MP_S1B", "MN_S1B")
    assert {placed.placement(device).center.x for device in control_devices} == {5}
    for select, devices in (
        ("S0", ("MP_S0B", "MN_S0B")),
        ("S1", ("MP_S1B", "MN_S1B")),
    ):
        gate_points = tuple(
            terminal_point(
                placed.problem.primitive(device),
                placed.placement(device),
                "g",
            )
            for device in devices
        )
        assert (
            min(
                placed.port(select).point.manhattan_distance(point)
                for point in gate_points
            )
            <= 4
        )

    xs = [placement.center.x for placement in placed.placements]
    ys = [placement.center.y for placement in placed.placements]
    assert max(xs) - min(xs) <= 28
    assert max(ys) - min(ys) <= 56


def test_tidy_turns_inward_mux_labels_away_from_graphics() -> None:
    result = draw_subckt(_subckt("pipeline_dual_tg_mux_x1.cdl"))
    routed = result.snapshots[3].state
    routes = list(routed.routes)
    for route_index, route in enumerate(routes):
        if route.net not in {"NAND_AB", "NOR_AB"}:
            continue
        routes[route_index] = replace(
            route,
            labels=tuple(
                replace(
                    label,
                    side=(PortSide.LEFT if label.point.x == 8 else PortSide.RIGHT),
                )
                for label in route.labels
            ),
        )
    inward = replace(routed, routes=tuple(routes))
    before = presentation_conflicts(inward)

    events: list[StageEvent] = []

    def observe(event: StageEvent) -> None:
        events.append(event)

    tidier = OrthogonalTidier()
    cleaned = tidier.tidy(inward, StageContext(observers=(observe,)))
    after = presentation_conflicts(cleaned)

    assert before.total > 0
    assert before.text_wire > 0
    assert after.total == 0
    observed_totals = [presentation_conflicts(event.state).total for event in events]
    assert observed_totals
    assert all(
        following <= current
        for current, following in zip(
            observed_totals,
            observed_totals[1:],
            strict=False,
        )
    )
    assert evaluate_routing(cleaned).hard_violations == ()
    for net in ("NAND_AB", "NOR_AB"):
        original = _route(inward, net)
        resolved = _route(cleaned, net)
        assert tuple((label.point, label.text) for label in resolved.labels) == tuple(
            (label.point, label.text) for label in original.labels
        )
        source_label = min(resolved.labels, key=lambda label: label.point.x)
        lane_labels = tuple(
            label for label in resolved.labels if label is not source_label
        )
        assert source_label.side == PortSide.RIGHT
        assert {label.side for label in lane_labels} == {PortSide.LEFT}
    assert tidier.tidy(cleaned, StageContext()) == cleaned


def test_dff_feedback_is_not_misclassified_as_a_tg_mux_bank() -> None:
    mux_only_rules = replace(
        IEEE_PUBLICATION_RULES,
        name="mux-only-topology-test",
        rules=tuple(
            rule
            for rule in IEEE_PUBLICATION_RULES.rules
            if rule.rule_id != DrawingRuleId.MASTER_SLAVE_LATCH_TOPOLOGY
        ),
    )
    result = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=PipelineConfig(
            partitioners=("connectivity",),
            placers=("topology",),
            routers=("astar",),
            tidiers=("orthogonal",),
        ),
        rules=mux_only_rules,
    )
    partition_state = result.snapshots[1].state

    assert dict(partition_state.annotations).get("partition_style") != "parallel-tg-mux"
    assert all(
        not partition.name.startswith("mux_lane_")
        for partition in partition_state.partitions
    )

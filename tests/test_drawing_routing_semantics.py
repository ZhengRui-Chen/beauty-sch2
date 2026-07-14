"""Electrical and aesthetic semantics for labels, hidden pins, and topology."""

from __future__ import annotations

from dataclasses import replace

import pytest

from beauty_sch.cdl import NetRoleRules
from beauty_sch.drawing import (
    IEEE_PUBLICATION_RULES,
    AStarRouter,
    DrawingRuleId,
    GridPoint,
    NegotiatedRouter,
    NetLabel,
    Orientation,
    PipelineConfig,
    StageContext,
    SvgRenderer,
    WirePath,
    built_in_registry,
    draw_subckt,
    evaluate_quality,
    evaluate_routing,
    expand_path,
    route_pin_points,
    terminal_point,
)
from tests.test_drawing_pipeline import _subckt


def test_default_router_wires_reused_logic_inputs_and_hides_bulk() -> None:
    result = draw_subckt(_subckt("pipeline_nand2_x1.cdl"))
    state = result.final_state
    routes = {route.net: route for route in state.routes}

    assert result.quality.electrical_status == "PASS"
    assert routes["A"].paths
    assert routes["A"].labels == ()
    assert "port:A" not in routes["A"].hidden_terminals
    assert routes["B"].paths
    assert {label.text for label in routes["B"].labels} == {"B"}
    assert {label.point for label in routes["B"].labels} == {
        state.port("B").point,
        terminal_point(
            state.problem.primitive("MPB"),
            state.placement("MPB"),
            "g",
        ),
    }
    assert "port:B" not in routes["B"].hidden_terminals
    assert {terminal for terminal in routes["VDD"].hidden_terminals} == {
        "MPA.b",
        "MPB.b",
        "port:VDD",
    }


def test_negotiated_router_can_accept_local_labels_for_long_gate_inputs() -> None:
    placed = draw_subckt(_subckt("pipeline_nand2_x1.cdl")).snapshots[2].state
    shifted = replace(
        placed,
        placements=tuple(
            replace(
                placement,
                center=GridPoint(placement.center.x + 24, placement.center.y),
            )
            for placement in placed.placements
        ),
        ports=tuple(
            port
            if port.net in {"A", "B"}
            else replace(port, point=GridPoint(port.point.x + 24, port.point.y))
            for port in placed.ports
        ),
    )

    routed = NegotiatedRouter(orders=("local-first",)).route(
        shifted,
        StageContext(),
    )
    report = evaluate_routing(routed)

    assert report.hard_violations == ()
    assert dict(routed.annotations)["routing_variant"] == "local-first:A+B"
    for net in ("A", "B"):
        route = next(item for item in routed.routes if item.net == net)
        assert any(label.point == shifted.port(net).point for label in route.labels)
    substitution = next(
        component
        for component in report.components
        if component.name == "label_substitution"
    )
    assert substitution.value == 0.0


def test_topology_placer_stacks_series_network_and_spreads_parallel_network() -> None:
    result = draw_subckt(
        _subckt("pipeline_nand2_x1.cdl"),
        config=PipelineConfig(
            placers=("topology",),
            routers=("astar",),
        ),
    )
    state = result.final_state

    assert dict(state.annotations)["placement_style"] == "series-parallel"
    assert state.placement("MNA").center.x == state.placement("MNB").center.x
    assert state.placement("MNA").center.y < state.placement("MNB").center.y
    assert state.placement("MPA").center.y == state.placement("MPB").center.y
    assert state.placement("MPA").center.x != state.placement("MPB").center.x


def test_topology_placer_rotates_transmission_gate_horizontally() -> None:
    result = draw_subckt(
        _subckt("pipeline_tg_x1.cdl"),
        config=PipelineConfig(placers=("topology",)),
    )
    state = result.final_state

    assert dict(state.annotations)["placement_style"] == "transmission-gate"
    assert state.placement("MTP").orientation in {
        Orientation.ROTATE_90,
        Orientation.ROTATE_270,
    }
    assert state.placement("MTN").orientation in {
        Orientation.ROTATE_90,
        Orientation.ROTATE_270,
        Orientation.MIRROR_ROTATE_90,
        Orientation.MIRROR_ROTATE_270,
    }
    assert state.placement("MTP").center.x == state.placement("MTN").center.x
    assert result.quality.electrical_status == "PASS"


def test_topology_placer_composes_compound_gate_and_sequential_motifs() -> None:
    and_result = draw_subckt(
        _subckt("generic_cells__and2_x4.cdl"),
        config=PipelineConfig(placers=("topology",), routers=("astar",)),
    )
    dff_result = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=PipelineConfig(placers=("topology",), routers=("astar",)),
    )

    assert dict(and_result.final_state.annotations)["placement_style"] == (
        "compound-motifs"
    )
    assert and_result.final_state.placement("MPINV0").center.x > max(
        and_result.final_state.placement(device).center.x
        for device in ("MPA0", "MPB0", "MNA0", "MNB0")
    )
    assert dict(dff_result.final_state.annotations)["placement_style"] == (
        "compound-motifs"
    )
    for device in ("MTGP0", "MTGN0", "MTG1P0", "MTG1N0"):
        assert dff_result.final_state.placement(device).orientation in {
            Orientation.ROTATE_90,
            Orientation.ROTATE_270,
            Orientation.MIRROR_ROTATE_90,
            Orientation.MIRROR_ROTATE_270,
        }
    assert [partition.name for partition in dff_result.final_state.partitions] == [
        "clock_phase",
        "input_tg",
        "master_latch",
        "transfer_tg",
        "slave_latch",
    ]
    assert and_result.quality.electrical_status == "PASS"
    assert dff_result.quality.electrical_status == "PASS"


def test_mismatched_virtual_labels_do_not_fake_connectivity() -> None:
    state = draw_subckt(_subckt("generic_cells__dffq_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "CKB")
    route = routes[index]
    labels = list(route.labels)
    labels[1] = replace(labels[1], text="NOT_A")
    routes[index] = replace(route, labels=tuple(labels))

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any("do not name the net" in item for item in report.hard_violations)
    assert any("does not connect" in item for item in report.hard_violations)


def test_all_matching_fake_aliases_cannot_replace_real_net_name() -> None:
    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "Y")
    route = routes[index]
    routes[index] = replace(
        route,
        paths=(),
        labels=tuple(
            NetLabel(point=point, text="FAKE")
            for _terminal, point in route_pin_points(state, "Y")
        ),
    )

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any("FAKE" in item for item in report.hard_violations)


def test_same_label_text_cannot_alias_two_distinct_cdl_nets() -> None:
    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    routes = tuple(
        replace(
            route,
            labels=(
                NetLabel(point=route_pin_points(state, route.net)[0][1], text="SHARED"),
            ),
        )
        if route.net in {"A", "Y"}
        else route
        for route in state.routes
    )

    report = evaluate_routing(replace(state, routes=routes))

    mismatches = [
        item for item in report.hard_violations if "do not name the net" in item
    ]
    assert len(mismatches) == 2


def test_different_net_terminal_coincidence_is_a_hard_violation() -> None:
    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    foreign_point = terminal_point(
        state.problem.primitive("MP0"),
        state.placement("MP0"),
        "g",
    )
    moved_ports = tuple(
        replace(port, point=foreign_point) if port.net == "Y" else port
        for port in state.ports
    )

    report = evaluate_routing(replace(state, ports=moved_ports))

    assert any("terminals coincide" in item for item in report.hard_violations)


def test_detached_label_and_hidden_non_bulk_port_are_hard_violations() -> None:
    state = draw_subckt(_subckt("pipeline_nand2_x1.cdl")).final_state
    routes = list(state.routes)
    a_index = next(index for index, route in enumerate(routes) if route.net == "A")
    routes[a_index] = replace(
        routes[a_index],
        labels=routes[a_index].labels
        + (NetLabel(point=GridPoint(-20, -20), text="A"),),
    )
    y_index = next(index for index, route in enumerate(routes) if route.net == "Y")
    routes[y_index] = replace(routes[y_index], hidden_terminals=("port:Y",))

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any("detached label" in item for item in report.hard_violations)
    assert any("illegally hides" in item for item in report.hard_violations)


def test_route_cost_is_invariant_to_wire_path_segmentation() -> None:
    state = draw_subckt(_subckt("pipeline_nor2_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.paths)
    route = routes[index]
    unit_paths = tuple(
        WirePath(points=edge) for path in route.paths for edge in expand_path(path)
    )
    segmented = replace(
        state,
        routes=tuple(
            replace(route, paths=unit_paths) if route_index == index else route
            for route_index, route in enumerate(routes)
        ),
    )

    original_report = evaluate_routing(state)
    segmented_report = evaluate_routing(segmented)

    assert original_report.hard_violations == segmented_report.hard_violations
    assert original_report.components == segmented_report.components


def test_router_presentation_policy_can_force_wires_and_visible_bulk() -> None:
    registry = built_in_registry()
    registry.register_router(AStarRouter(use_net_labels=False, hide_bulk=False))

    result = draw_subckt(
        _subckt("pipeline_inv_x1.cdl"),
        registry=registry,
        config=PipelineConfig(placers=("topology",), routers=("astar",)),
    )
    routes = {route.net: route for route in result.final_state.routes}

    assert result.quality.electrical_status == "PASS"
    assert routes["A"].paths
    assert routes["A"].labels == ()
    assert routes["VDD"].hidden_terminals == ()


def test_signal_body_bias_is_routed_and_never_hidden() -> None:
    result = draw_subckt(_subckt("pipeline_body_bias_inv.cdl"))
    body_route = next(route for route in result.final_state.routes if route.net == "B")

    assert result.quality.electrical_status == "PASS"
    assert body_route.hidden_terminals == ()
    assert body_route.paths
    assert 'data-terminal="MN0.b"' in SvgRenderer().render(result.final_state)


def test_opposite_rail_bulk_connections_remain_explicit() -> None:
    result = draw_subckt(_subckt("pipeline_explicit_body_inv.cdl"))
    routes = {route.net: route for route in result.final_state.routes}
    svg = SvgRenderer().render(result.final_state)

    assert result.quality.electrical_status == "PASS"
    assert "MN0.b" not in routes["VDD"].hidden_terminals
    assert "MP0.b" not in routes["VSS"].hidden_terminals
    assert 'data-terminal="MN0.b"' in svg
    assert 'data-terminal="MP0.b"' in svg


def test_malformed_diode_bulk_hide_is_reported_without_crashing() -> None:
    state = draw_subckt(_subckt("pipeline_diode_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "A")
    routes[index] = replace(routes[index], hidden_terminals=("D0.b",))

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any("unknown terminals" in item for item in report.hard_violations)
    assert any("illegally hides" in item for item in report.hard_violations)


def test_hidden_port_label_at_port_point_remains_visible() -> None:
    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "Y")
    route = routes[index]
    port = state.port("Y")
    routes[index] = replace(
        route,
        labels=(NetLabel(point=port.point, text="Y", side=port.side),),
        hidden_terminals=("port:Y",),
    )
    labelled = replace(state, routes=tuple(routes))

    report = evaluate_routing(labelled)
    svg = SvgRenderer().render(labelled)

    assert report.hard_violations == ()
    assert 'data-label="Y"' in svg
    assert svg.count(">Y</text>") == 1


def test_two_terminal_diode_is_placed_and_routed_without_port_collision() -> None:
    result = draw_subckt(_subckt("pipeline_diode_x1.cdl"))

    assert result.quality.electrical_status == "PASS"
    assert result.final_state.port("A").point != result.final_state.port("C").point
    assert result.final_state.port("A").side.value == "left"
    assert result.final_state.port("C").side.value == "right"


def test_bulk_only_well_is_hidden_without_changing_the_electrical_net() -> None:
    defaults = NetRoleRules()
    rules = NetRoleRules(
        power_nets=(*defaults.power_nets, "VNW"),
        ground_nets=defaults.ground_nets,
    )

    result = draw_subckt(
        _subckt("pipeline_separate_well_inv.cdl"),
        net_role_rules=rules,
    )
    route = next(item for item in result.final_state.routes if item.net == "VNW")
    svg = SvgRenderer().render(result.final_state)

    assert result.quality.electrical_status == "PASS"
    assert result.final_state.problem.net("VNW").is_port
    assert route.paths == ()
    assert route.labels == ()
    assert set(route.hidden_terminals) == {"MP0.b", "port:VNW"}
    assert 'data-terminal="MP0.b"' not in svg
    assert 'data-label="VNW"' not in svg


def test_bulk_only_well_rule_can_be_disabled_for_debugging() -> None:
    explicit_bulk_rules = replace(
        IEEE_PUBLICATION_RULES,
        name="explicit-bulk-test",
        rules=tuple(
            rule
            for rule in IEEE_PUBLICATION_RULES.rules
            if rule.rule_id != DrawingRuleId.BULK_ONLY_WELL_HIDDEN
        ),
    )
    result = draw_subckt(
        _subckt("pipeline_separate_well_inv.cdl"),
        rules=explicit_bulk_rules,
    )
    route = next(item for item in result.final_state.routes if item.net == "VNW")
    svg = SvgRenderer().render(result.final_state)

    assert result.quality.electrical_status == "PASS"
    assert route.hidden_terminals == ()
    assert {label.text for label in route.labels} == {"VNW"}
    assert 'data-terminal="MP0.b"' in svg
    assert 'data-label="VNW"' in svg


def test_non_gate_all_label_drawing_scores_below_default_wired_drawing() -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    state = result.final_state
    all_label_routes = []
    for route in state.routes:
        hidden = set(route.hidden_terminals)
        points = tuple(
            dict.fromkeys(
                point
                for terminal, point in route_pin_points(state, route.net)
                if terminal not in hidden
            )
        )
        all_label_routes.append(
            replace(
                route,
                paths=(),
                junctions=(),
                labels=tuple(NetLabel(point=point, text=route.net) for point in points),
            )
        )
    all_label_quality = evaluate_quality(replace(state, routes=tuple(all_label_routes)))

    assert all_label_quality.electrical_status == "PASS"
    assert all_label_quality.score < result.quality.score


def test_port_cannot_be_moved_onto_same_net_device_pin() -> None:
    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    drain = terminal_point(
        state.problem.primitive("MP0"),
        state.placement("MP0"),
        "d",
    )
    moved_ports = tuple(
        replace(port, point=drain) if port.net == "Y" else port for port in state.ports
    )

    report = evaluate_routing(replace(state, ports=moved_ports))

    assert any("port Y coincides" in item for item in report.hard_violations)
    assert any(
        "port Y on right is not outside" in item for item in report.hard_violations
    )


def test_output_label_may_hide_port_but_cannot_outscore_explicit_output_wire() -> None:
    result = draw_subckt(_subckt("pipeline_inv_x1.cdl"))
    state = result.final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "Y")
    p_drain = terminal_point(
        state.problem.primitive("MP0"),
        state.placement("MP0"),
        "d",
    )
    n_drain = terminal_point(
        state.problem.primitive("MN0"),
        state.placement("MN0"),
        "d",
    )
    routes[index] = replace(
        routes[index],
        paths=(WirePath(points=(p_drain, n_drain)),),
        junctions=(),
        labels=(NetLabel(point=p_drain, text="Y"),),
        hidden_terminals=("port:Y",),
    )
    labelled_quality = evaluate_quality(replace(state, routes=tuple(routes)))

    assert labelled_quality.electrical_status == "PASS"
    assert labelled_quality.score < result.quality.score


def test_dangling_stub_on_labelled_control_net_is_a_hard_violation() -> None:
    state = draw_subckt(_subckt("generic_cells__dffq_x1.cdl")).final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "CKB")
    start = routes[index].labels[0].point
    routes[index] = replace(
        routes[index],
        paths=(WirePath(points=(start, GridPoint(start.x - 1, start.y))),),
    )

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any("dangling wire endpoints" in item for item in report.hard_violations)


def test_invisible_bulk_only_port_coordinates_cannot_change_aesthetic_score() -> None:
    state = draw_subckt(_subckt("pipeline_tg_x1.cdl")).final_state
    moved_ports = tuple(
        replace(port, point=GridPoint(6, 3))
        if port.net == "VDD"
        else replace(port, point=GridPoint(6, 11))
        if port.net == "VSS"
        else port
        for port in state.ports
    )
    moved = replace(state, ports=moved_ports)

    original_quality = evaluate_quality(state)
    moved_quality = evaluate_quality(moved)

    assert SvgRenderer().render(state) == SvgRenderer().render(moved)
    assert moved_quality.electrical_status == "PASS"
    assert moved_quality.score == original_quality.score
    assert moved_quality.reports[1].components == original_quality.reports[1].components


@pytest.mark.parametrize("net_name", ("M", "S"))
def test_internal_dff_net_cannot_outscore_wires_by_becoming_all_labels(
    net_name: str,
) -> None:
    result = draw_subckt(_subckt("generic_cells__dffq_x1.cdl"))
    state = result.final_state
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == net_name)
    route = routes[index]
    hidden = set(route.hidden_terminals)
    visible_points = tuple(
        dict.fromkeys(
            point
            for terminal, point in route_pin_points(state, net_name)
            if terminal not in hidden
        )
    )
    routes[index] = replace(
        route,
        paths=(),
        junctions=(),
        labels=tuple(NetLabel(point=point, text=net_name) for point in visible_points),
    )
    labelled_quality = evaluate_quality(replace(state, routes=tuple(routes)))

    assert labelled_quality.electrical_status == "PASS"
    assert labelled_quality.score < result.quality.score


def test_inverter_generated_clock_control_prefers_checked_local_labels() -> None:
    result = draw_subckt(_subckt("generic_cells__dffq_x1.cdl"))
    state = result.final_state
    route = next(route for route in state.routes if route.net == "CKB")

    assert result.quality.electrical_status == "PASS"
    p_drain = terminal_point(
        state.problem.primitive("MCKP0"),
        state.placement("MCKP0"),
        "d",
    )
    n_drain = terminal_point(
        state.problem.primitive("MCKN0"),
        state.placement("MCKN0"),
        "d",
    )
    center = GridPoint(p_drain.x, (p_drain.y + n_drain.y) // 2)
    assert route.paths == (WirePath(points=(p_drain, n_drain)),)
    assert route.junctions == ()
    assert {label.text for label in route.labels} == {"CKB"}
    assert len(route.labels) == 3
    assert center in {label.point for label in route.labels}
    assert p_drain not in {label.point for label in route.labels}
    assert n_drain not in {label.point for label in route.labels}

    state_route = next(item for item in state.routes if item.net == "QB")
    assert state_route.paths
    assert state_route.labels == ()


def test_label_on_clean_crossover_is_a_hard_visual_ambiguity() -> None:
    state = draw_subckt(_subckt("generic_cells__dffq_x1.cdl")).final_state
    point_nets: dict[GridPoint, set[str]] = {}
    for route in state.routes:
        for path in route.paths:
            for edge in expand_path(path):
                for point in edge:
                    point_nets.setdefault(point, set()).add(route.net)
    crossing_point = next(
        point for point, owners in point_nets.items() if len(owners) > 1
    )
    routes = list(state.routes)
    index = next(index for index, route in enumerate(routes) if route.net == "CKB")
    routes[index] = replace(
        routes[index],
        labels=routes[index].labels + (NetLabel(point=crossing_point, text="CKB"),),
    )

    report = evaluate_routing(replace(state, routes=tuple(routes)))

    assert any(
        "label for CKB touches foreign wire" in item for item in report.hard_violations
    )

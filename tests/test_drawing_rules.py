"""Executable drawing-rule regressions across the complete pipeline."""

from __future__ import annotations

from dataclasses import replace

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing import (
    DIAGNOSTIC_RULES,
    IEEE_PUBLICATION_RULES,
    STRICT_NO_CROSSING_RULES,
    AlgorithmRegistry,
    CrossingPolicy,
    DebugSkin,
    DrawingRuleId,
    DrawingRuleSet,
    GridPoint,
    NetRoute,
    Partitioner,
    PipelineConfig,
    Placer,
    Router,
    SchematicState,
    StageContext,
    SvgRenderer,
    Tidier,
    WirePath,
    build_pipeline,
    built_in_registry,
    draw_subckt,
    evaluate_routing,
    expand_path,
    terminal_point,
)
from tests.test_drawing_pipeline import _subckt

_DFF_CONFIG = PipelineConfig(
    partitioners=("connectivity",),
    placers=("topology",),
    routers=("astar",),
    tidiers=("orthogonal",),
)


class _RuleRecordingPartitioner:
    """Record the exact rule object received at the partition boundary."""

    def __init__(
        self,
        delegate: Partitioner,
        seen: list[DrawingRuleSet],
    ) -> None:
        self._delegate = delegate
        self._seen = seen

    @property
    def name(self) -> str:
        """Reuse the wrapped registry name."""

        return self._delegate.name

    def partition(
        self,
        state: SchematicState,
        context: StageContext,
    ) -> SchematicState:
        """Record and delegate one partition call."""

        self._seen.append(context.rules)
        return self._delegate.partition(state, context)


class _RuleRecordingPlacer:
    """Record the exact rule object received at the placement boundary."""

    def __init__(self, delegate: Placer, seen: list[DrawingRuleSet]) -> None:
        self._delegate = delegate
        self._seen = seen

    @property
    def name(self) -> str:
        """Reuse the wrapped registry name."""

        return self._delegate.name

    def place(
        self,
        state: SchematicState,
        context: StageContext,
    ) -> SchematicState:
        """Record and delegate one placement call."""

        self._seen.append(context.rules)
        return self._delegate.place(state, context)


class _RuleRecordingRouter:
    """Record the exact rule object received at the routing boundary."""

    def __init__(self, delegate: Router, seen: list[DrawingRuleSet]) -> None:
        self._delegate = delegate
        self._seen = seen

    @property
    def name(self) -> str:
        """Reuse the wrapped registry name."""

        return self._delegate.name

    def route(
        self,
        state: SchematicState,
        context: StageContext,
    ) -> SchematicState:
        """Record and delegate one routing call."""

        self._seen.append(context.rules)
        return self._delegate.route(state, context)


class _RuleRecordingTidier:
    """Record the exact rule object received at the tidy boundary."""

    def __init__(self, delegate: Tidier, seen: list[DrawingRuleSet]) -> None:
        self._delegate = delegate
        self._seen = seen

    @property
    def name(self) -> str:
        """Reuse the wrapped registry name."""

        return self._delegate.name

    def tidy(
        self,
        state: SchematicState,
        context: StageContext,
    ) -> SchematicState:
        """Record and delegate one tidy call."""

        self._seen.append(context.rules)
        return self._delegate.tidy(state, context)


def _recording_registry(seen: list[DrawingRuleSet]) -> AlgorithmRegistry:
    """Wrap one deterministic algorithm at every pipeline boundary."""

    registry = built_in_registry()
    registry.register_partitioner(
        _RuleRecordingPartitioner(registry.partitioners["connectivity"], seen)
    )
    registry.register_placer(_RuleRecordingPlacer(registry.placers["topology"], seen))
    registry.register_router(_RuleRecordingRouter(registry.routers["astar"], seen))
    registry.register_tidier(_RuleRecordingTidier(registry.tidiers["orthogonal"], seen))
    return registry


def _route(state: SchematicState, net: str) -> NetRoute:
    """Return one named route from a completed state."""

    return next(route for route in state.routes if route.net == net)


def _clean_crossing_state() -> SchematicState:
    """Return a legal inverter drawing with one unrelated clean crossing."""

    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    routes = {route.net: route for route in state.routes}
    routes["A"] = replace(
        routes["A"],
        paths=(
            WirePath((GridPoint(2, 7), GridPoint(3, 7))),
            WirePath((GridPoint(3, 7), GridPoint(3, 5), GridPoint(4, 5))),
            WirePath((GridPoint(3, 7), GridPoint(3, 9), GridPoint(4, 9))),
        ),
        junctions=(GridPoint(3, 7),),
    )
    routes["Y"] = replace(
        routes["Y"],
        paths=(
            WirePath((GridPoint(5, 6), GridPoint(2, 6))),
            WirePath(
                (
                    GridPoint(2, 6),
                    GridPoint(2, 3),
                    GridPoint(7, 3),
                    GridPoint(7, 8),
                    GridPoint(5, 8),
                )
            ),
            WirePath((GridPoint(7, 7), GridPoint(8, 7))),
        ),
        junctions=(GridPoint(7, 7),),
    )
    return replace(
        state,
        routes=tuple(routes[route.net] for route in state.routes),
    )


def _semantic_dff_columns(state: SchematicState) -> tuple[int, ...]:
    """Return representative x columns in DFF data-flow order."""

    representatives = (
        "MCKP0",
        "MTGP0",
        "MMP0",
        "MFBP0",
        "MTG1P0",
        "MSP0",
        "MOP0",
    )
    return tuple(state.placement(device).center.x for device in representatives)


def _inverter_relations(state: SchematicState) -> set[tuple[str, str]]:
    """Return ``(input, output)`` relations of complementary inverter pairs."""

    pmos = tuple(
        primitive
        for primitive in state.problem.primitives
        if primitive.kind == DeviceKind.PMOS
    )
    nmos = tuple(
        primitive
        for primitive in state.problem.primitives
        if primitive.kind == DeviceKind.NMOS
    )
    relations: set[tuple[str, str]] = set()
    for p_device in pmos:
        for n_device in nmos:
            gate = p_device.net_for("g")
            output = p_device.net_for("d")
            if n_device.net_for("g") != gate or n_device.net_for("d") != output:
                continue
            if state.problem.net(p_device.net_for("s")).role != NetRole.POWER:
                continue
            if state.problem.net(n_device.net_for("s")).role != NetRole.GROUND:
                continue
            relations.add((gate, output))
    return relations


def test_crossing_profiles_distinguish_plain_forbidden_and_explicit_ink() -> None:
    """A clean crossing is policy, not an unconditional electrical failure."""

    assert IEEE_PUBLICATION_RULES.crossing_policy == CrossingPolicy.PLAIN
    assert STRICT_NO_CROSSING_RULES.crossing_policy == CrossingPolicy.FORBID
    assert DIAGNOSTIC_RULES.crossing_policy == CrossingPolicy.EXPLICIT

    state = _clean_crossing_state()
    publication = evaluate_routing(state, IEEE_PUBLICATION_RULES)
    strict = evaluate_routing(state, STRICT_NO_CROSSING_RULES)
    publication_svg = SvgRenderer().render(state)
    diagnostic_svg = SvgRenderer(skin=DebugSkin()).render(state)

    assert publication.hard_violations == ()
    assert not any(
        "forbids different-net crossing" in item for item in publication.hard_violations
    )
    assert any(
        "forbids different-net crossing" in item for item in strict.hard_violations
    )
    assert 'data-crossing="jump"' not in publication_svg
    assert 'class="crossover-mask"' not in publication_svg
    assert 'data-crossing="jump"' in diagnostic_svg
    assert 'class="crossover-mask"' in diagnostic_svg


def test_geometry_rule_is_injected_by_identity_and_changes_dff_motif_pitch() -> None:
    """One immutable rule object reaches every plugin and controls placement."""

    rules = replace(
        IEEE_PUBLICATION_RULES,
        geometry=replace(IEEE_PUBLICATION_RULES.geometry, motif_pitch=6),
    )
    seen: list[DrawingRuleSet] = []
    registry = _recording_registry(seen)

    assert StageContext(rules=rules).rules is rules
    assert build_pipeline(_DFF_CONFIG, registry=registry, rules=rules).rules is rules

    default = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
    )
    widened = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
        registry=registry,
        rules=rules,
    )

    default_columns = _semantic_dff_columns(default.final_state)
    widened_columns = _semantic_dff_columns(widened.final_state)
    assert (
        tuple(
            right - left
            for left, right in zip(default_columns, default_columns[1:], strict=False)
        )
        == (4,) * 6
    )
    assert (
        tuple(
            right - left
            for left, right in zip(widened_columns, widened_columns[1:], strict=False)
        )
        == (6,) * 6
    )
    assert len(seen) == 4
    assert all(received is rules for received in seen)


def test_dff_semantic_partition_keeps_clock_tgs_and_latches_intact() -> None:
    """DFF partitioning exposes five electrical motifs without splitting TGs."""

    result = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
    )
    partition_snapshot = result.snapshots[1]
    partition_state = partition_snapshot.state
    partitions = {
        partition.name: set(partition.members)
        for partition in partition_state.partitions
    }

    assert tuple(partition.name for partition in partition_state.partitions) == (
        "clock_phase",
        "input_tg",
        "master_latch",
        "transfer_tg",
        "slave_latch",
    )
    assert partitions == {
        "clock_phase": {"MCKN0", "MCKP0"},
        "input_tg": {"MTGN0", "MTGP0"},
        "master_latch": {"MFBN0", "MFBP0", "MMN0", "MMP0"},
        "transfer_tg": {"MTG1N0", "MTG1P0"},
        "slave_latch": {"MON0", "MOP0", "MSN0", "MSP0"},
    }
    members = [
        member
        for partition in partition_state.partitions
        for member in partition.members
    ]
    assert len(members) == len(set(members)) == 14
    semantic_split = next(
        component
        for component in partition_snapshot.cost.components
        if component.name == "semantic_split"
    )
    assert semantic_split.value == 0.0
    assert semantic_split.evidence == "split complementary motifs=0"


def test_inverter_output_uses_centered_drain_trunk_and_port_axis() -> None:
    """The inverter output leaves from the arithmetic midpoint of both drains."""

    state = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    drains = sorted(
        (
            terminal_point(primitive, state.placement(primitive.name), "d")
            for primitive in state.problem.primitives
            if primitive.net_for("d") == "Y"
        ),
        key=lambda point: point.y,
    )
    assert len(drains) == 2
    assert drains[0].x == drains[1].x
    midpoint = GridPoint(
        (drains[0].x + drains[1].x) // 2,
        (drains[0].y + drains[1].y) // 2,
    )
    route = _route(state, "Y")
    endpoints = {
        frozenset((path.points[0], path.points[-1]))
        for path in route.paths
        if len(path.points) == 2
    }

    assert frozenset((drains[0], midpoint)) in endpoints
    assert frozenset((midpoint, drains[1])) in endpoints
    assert frozenset((midpoint, state.port("Y").point)) in endpoints
    assert state.port("Y").point.y == midpoint.y


def test_dff_has_two_physical_feedback_pairs_and_plain_latch_crossings() -> None:
    """Both static latches stay wired while publication crossings remain plain."""

    state = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
    ).final_state
    relations = _inverter_relations(state)
    reciprocal_pairs = {
        frozenset((source, destination))
        for source, destination in relations
        if (destination, source) in relations
    }

    assert reciprocal_pairs == {
        frozenset(("M", "S")),
        frozenset(("Q", "QB")),
    }
    for net in {net for pair in reciprocal_pairs for net in pair}:
        route = _route(state, net)
        assert route.paths
        assert route.labels == ()
        assert route.hidden_terminals == ()

    routing = evaluate_routing(state, IEEE_PUBLICATION_RULES)
    crossing = next(
        component for component in routing.components if component.name == "crossings"
    )
    svg = SvgRenderer().render(state)

    assert routing.hard_violations == ()
    assert crossing.value == 0.0
    assert crossing.evidence == ("crossings=4, latch=4, unrelated=0, data_lane=0")
    assert 'data-crossing="jump"' not in svg
    assert 'class="crossover-mask"' not in svg

    data_y = IEEE_PUBLICATION_RULES.geometry.data_axis - 1
    assert state.port("D").point.y == state.port("Q").point.y == data_y
    route_points = {
        net: {
            point
            for path in _route(state, net).paths
            for edge in expand_path(path)
            for point in edge
        }
        for net in ("M", "S", "Q", "QB")
    }
    feedback_crossings = (route_points["M"] & route_points["S"]) | (
        route_points["Q"] & route_points["QB"]
    )
    assert feedback_crossings == {
        GridPoint(9, 7),
        GridPoint(12, 7),
        GridPoint(21, 7),
        GridPoint(24, 7),
    }
    assert all(point.y != data_y for point in feedback_crossings)
    device_terminals = {
        terminal_point(primitive, state.placement(primitive.name), pin.terminal)
        for primitive in state.problem.primitives
        for pin in primitive.pins
    }
    assert feedback_crossings.isdisjoint(device_terminals)


def test_dff_lane_rule_penalizes_feedback_on_the_external_data_row() -> None:
    """Lane separation is executable policy rather than a renderer convention."""

    unseparated_rules = replace(
        IEEE_PUBLICATION_RULES,
        name="ieee-without-separated-dff-lanes",
        rules=tuple(
            rule
            for rule in IEEE_PUBLICATION_RULES.rules
            if rule.rule_id != DrawingRuleId.SEPARATE_DATA_FEEDBACK_LANES
        ),
    )
    separated = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
    ).final_state
    unseparated = draw_subckt(
        _subckt("generic_cells__dffq_x1.cdl"),
        config=_DFF_CONFIG,
        rules=unseparated_rules,
    ).final_state
    separated_crossing = next(
        component
        for component in evaluate_routing(
            separated,
            IEEE_PUBLICATION_RULES,
        ).components
        if component.name == "crossings"
    )
    unseparated_crossing = next(
        component
        for component in evaluate_routing(
            unseparated,
            IEEE_PUBLICATION_RULES,
        ).components
        if component.name == "crossings"
    )

    assert separated.port("D").point.y == separated.port("Q").point.y == 6
    assert unseparated.port("D").point.y == unseparated.port("Q").point.y == 7
    assert separated_crossing.value == 0.0
    assert separated_crossing.evidence.endswith("data_lane=0")
    assert unseparated_crossing.value > separated_crossing.value
    assert unseparated_crossing.evidence.endswith("data_lane=4")


def test_conventional_bulk_is_hidden_but_explicit_body_geometry_remains() -> None:
    """Only conventional same-rail body ties may disappear from publication."""

    conventional = draw_subckt(_subckt("pipeline_inv_x1.cdl")).final_state
    explicit = draw_subckt(_subckt("pipeline_explicit_body_inv.cdl")).final_state
    conventional_hidden = {
        terminal for route in conventional.routes for terminal in route.hidden_terminals
    }
    explicit_hidden = {
        terminal for route in explicit.routes for terminal in route.hidden_terminals
    }
    conventional_svg = SvgRenderer().render(conventional)
    explicit_svg = SvgRenderer().render(explicit)

    assert {"MP0.b", "MN0.b"} <= conventional_hidden
    assert {"MP0.b", "MN0.b"}.isdisjoint(explicit_hidden)
    assert 'data-symbol-part="body-plate"' not in conventional_svg
    assert 'data-symbol-part="body-lead"' not in conventional_svg
    assert explicit_svg.count('data-symbol-part="body-plate"') == 2
    assert explicit_svg.count('data-symbol-part="body-lead"') == 2

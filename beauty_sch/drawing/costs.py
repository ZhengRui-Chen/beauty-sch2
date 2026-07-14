"""Hard validators and aesthetic cost models for drawing stages."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import fmean
from typing import Protocol

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.ir import (
    DevicePlacement,
    DrawingStage,
    GridPoint,
    PortSide,
    Primitive,
    SchematicProblem,
    SchematicState,
    WirePath,
    expand_path,
    route_pin_points,
    terminal_point,
)
from beauty_sch.drawing.presentation import presentation_conflicts
from beauty_sch.drawing.problem import (
    can_hide_bulk_net,
    can_hide_bulk_terminal,
    infer_port_side,
    prefers_local_labels,
    supports_hybrid_gate_labels,
)
from beauty_sch.drawing.rules import (
    IEEE_PUBLICATION_RULES,
    CrossingPolicy,
    DrawingRuleId,
    DrawingRuleSet,
)


@dataclass(frozen=True, slots=True)
class CostComponent:
    """One named, normalized soft-cost term.  Lower is better."""

    name: str
    value: float
    weight: float
    evidence: str = ""

    @property
    def weighted_value(self) -> float:
        """Return this component's contribution to the total cost."""

        return self.value * self.weight


@dataclass(frozen=True, slots=True)
class CostReport:
    """Hard violations and an explainable weighted soft objective."""

    stage: DrawingStage
    components: tuple[CostComponent, ...]
    hard_violations: tuple[str, ...] = ()

    @property
    def total(self) -> float:
        """Return the weighted soft cost."""

        return sum(component.weighted_value for component in self.components)

    @property
    def selection_key(self) -> tuple[int, float, tuple[float, ...]]:
        """Return a deterministic legality-first candidate ordering key."""

        return (
            len(self.hard_violations),
            self.total,
            tuple(component.value for component in self.components),
        )


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Independent final electrical verdict and 0--100 aesthetic score."""

    electrical_status: str
    score: float
    grade: str
    confidence: float
    dimensions: tuple[tuple[str, float], ...]
    hard_violations: tuple[str, ...]
    reports: tuple[CostReport, ...]


class AestheticCostModel(Protocol):
    """Replaceable soft objective that cannot override electrical legality."""

    def partition_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return soft components for a partition candidate."""

    def placement_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return soft components for a placement candidate."""

    def routing_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return soft components for a routing candidate."""

    def tidy_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return soft components for a tidy candidate."""


@dataclass(frozen=True, slots=True)
class DefaultAestheticCostModel:
    """Default explainable soft objective for all four drawing stages."""

    def partition_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return default partition aesthetics."""

        return evaluate_partition(state).components

    def placement_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return default placement aesthetics."""

        return evaluate_placement(state).components

    def routing_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return default routing aesthetics."""

        return evaluate_routing(state).components

    def tidy_components(self, state: SchematicState) -> tuple[CostComponent, ...]:
        """Return default tidy aesthetics."""

        return evaluate_tidy(state).components


def evaluate_partition(state: SchematicState) -> CostReport:
    """Evaluate partition completeness, cuts, balance, and semantic cohesion."""

    expected = {primitive.name for primitive in state.problem.primitives}
    seen: list[str] = [member for part in state.partitions for member in part.members]
    seen_set = set(seen)
    hard: list[str] = []
    if not expected:
        hard.append("drawing problem contains no primitives")
    partition_names = [partition.name for partition in state.partitions]
    duplicate_partition_names = sorted(
        name for name in set(partition_names) if partition_names.count(name) > 1
    )
    if duplicate_partition_names:
        hard.append(
            "partition names are not unique: " + ", ".join(duplicate_partition_names)
        )
    empty_partitions = sorted(
        partition.name for partition in state.partitions if not partition.members
    )
    if empty_partitions:
        hard.append(f"empty partitions: {', '.join(empty_partitions)}")
    missing = sorted(expected - seen_set)
    extras = sorted(seen_set - expected)
    duplicates = sorted(name for name in seen_set if seen.count(name) > 1)
    if missing:
        hard.append(f"partition missing devices: {', '.join(missing)}")
    if extras:
        hard.append(f"partition contains unknown devices: {', '.join(extras)}")
    if duplicates:
        hard.append(f"devices appear in multiple partitions: {', '.join(duplicates)}")
    if expected and not state.partitions:
        hard.append("no partitions produced")

    membership = {
        member: partition.name
        for partition in state.partitions
        for member in partition.members
    }
    signal_nets = [net for net in state.problem.nets if net.role == NetRole.SIGNAL]
    cut_weight = 0.0
    possible_cut_weight = 0.0
    for net in signal_nets:
        touching = {
            membership[primitive.name]
            for primitive in state.problem.primitives
            if primitive.name in membership
            and any(pin.net == net.name for pin in primitive.pins)
        }
        device_count = sum(
            any(pin.net == net.name for pin in primitive.pins)
            for primitive in state.problem.primitives
        )
        port_weight = 1.5 if net.is_port else 1.0
        possible_cut_weight += port_weight * max(1, device_count - 1)
        cut_weight += port_weight * max(0, len(touching) - 1)
    cut_ratio = cut_weight / max(1.0, possible_cut_weight)

    sizes = [len(part.members) for part in state.partitions]
    imbalance = 0.0
    oversize = 0.0
    if sizes:
        imbalance = (max(sizes) - min(sizes)) / max(1, sum(sizes))
        device_count = max(1, len(expected))
        oversize = sum(max(0, size - 6) ** 2 for size in sizes) / device_count**2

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
    complementary_motifs = {
        frozenset((p_device.name, n_device.name))
        for p_device in pmos
        for n_device in nmos
        if _primitives_form_static_pair(state.problem, p_device, n_device)
        or _primitives_form_transmission_gate(p_device, n_device)
    }
    semantic_splits = sum(
        len({membership.get(device, "") for device in pair}) > 1
        for pair in complementary_motifs
    )
    semantic_split_ratio = semantic_splits / max(1, len(complementary_motifs))

    ideal_parts = max(1, math.ceil(max(1, len(expected)) / 6))
    fragmentation = max(0, len(sizes) - ideal_parts) / max(1, len(expected))
    return CostReport(
        stage=DrawingStage.PARTITION,
        hard_violations=tuple(hard),
        components=(
            CostComponent("cut_nets", cut_ratio, 0.40, f"weighted cuts={cut_weight:g}"),
            CostComponent("imbalance", imbalance, 0.15),
            CostComponent("oversize", oversize, 0.20),
            CostComponent(
                "semantic_split",
                semantic_split_ratio,
                0.20,
                f"split complementary motifs={semantic_splits}",
            ),
            CostComponent("fragmentation", fragmentation, 0.05),
        ),
    )


def evaluate_placement(
    state: SchematicState,
    *,
    require_partition: bool = True,
) -> CostReport:
    """Evaluate grid legality and standard-cell schematic placement quality.

    ``require_partition`` exists for the independent visual-program compiler,
    whose semantic motifs may overlap and therefore cannot be represented by
    the legacy non-overlapping :class:`Partition` contract.  The default keeps
    the four-stage pipeline's historical validation behavior unchanged.
    """

    hard = list(evaluate_partition(state).hard_violations) if require_partition else []
    expected = {primitive.name for primitive in state.problem.primitives}
    placed_names = [placement.device for placement in state.placements]
    missing = sorted(expected - set(placed_names))
    extras = sorted(set(placed_names) - expected)
    duplicates = sorted(
        name for name in set(placed_names) if placed_names.count(name) > 1
    )
    if missing:
        hard.append(f"placement missing devices: {', '.join(missing)}")
    if extras:
        hard.append(f"placement contains unknown devices: {', '.join(extras)}")
    if duplicates:
        hard.append(f"devices placed more than once: {', '.join(duplicates)}")

    for index, left in enumerate(state.placements):
        for right in state.placements[index + 1 :]:
            if (
                abs(left.center.x - right.center.x) < 3
                and abs(left.center.y - right.center.y) < 3
            ):
                hard.append(f"symbol overlap: {left.device}, {right.device}")

    expected_ports = set(state.problem.ports)
    actual_ports = [port.net for port in state.ports]
    missing_ports = sorted(expected_ports - set(actual_ports))
    extra_ports = sorted(set(actual_ports) - expected_ports)
    duplicate_ports = sorted(
        net for net in set(actual_ports) if actual_ports.count(net) > 1
    )
    if missing_ports:
        hard.append(f"placement missing ports: {', '.join(missing_ports)}")
    if extra_ports:
        hard.append(f"placement contains unknown ports: {', '.join(extra_ports)}")
    if duplicate_ports:
        hard.append(f"ports placed more than once: {', '.join(duplicate_ports)}")

    valid_placements = tuple(
        placement for placement in state.placements if placement.device in expected
    )
    if valid_placements:
        min_device_y = min(item.center.y for item in valid_placements) - 1
        max_device_y = max(item.center.y for item in valid_placements) + 1
        device_terminals = {
            terminal_point(primitive, state.placement(primitive.name), pin.terminal)
            for primitive in state.problem.primitives
            if primitive.name in set(placed_names)
            for pin in primitive.pins
        }
        for port in state.ports:
            if port.net not in expected_ports:
                continue
            if port.point in device_terminals:
                hard.append(
                    f"port {port.net} coincides with a device terminal at {port.point}"
                )
            net_terminals = [
                terminal_point(
                    primitive,
                    state.placement(primitive.name),
                    pin.terminal,
                )
                for primitive in state.problem.primitives
                if primitive.name in set(placed_names)
                for pin in primitive.pins
                if pin.net == port.net
            ]
            boundary_violation = (
                port.side == PortSide.LEFT
                and bool(net_terminals)
                and port.point.x >= min(point.x for point in net_terminals)
                or port.side == PortSide.RIGHT
                and bool(net_terminals)
                and port.point.x <= max(point.x for point in net_terminals)
                or port.side == PortSide.TOP
                and port.point.y >= min_device_y
                or port.side == PortSide.BOTTOM
                and port.point.y <= max_device_y
            )
            if boundary_violation:
                hard.append(
                    f"port {port.net} on {port.side.value} is not outside the "
                    "device footprint"
                )

    device_pin_points: dict[str, list[GridPoint]] = {
        net.name: [] for net in state.problem.nets
    }
    hidden_terminals = {
        terminal for route in state.routes for terminal in route.hidden_terminals
    }
    for primitive in state.problem.primitives:
        try:
            placement = state.placement(primitive.name)
        except KeyError:
            continue
        for pin in primitive.pins:
            if f"{primitive.name}.{pin.terminal}" in hidden_terminals:
                continue
            device_pin_points[pin.net].append(
                terminal_point(primitive, placement, pin.terminal)
            )
    pin_points = {net: list(points) for net, points in device_pin_points.items()}
    for port in state.ports:
        if port.net in pin_points and f"port:{port.net}" not in hidden_terminals:
            pin_points[port.net].append(port.point)

    hpwl = 0
    active_nets = 0
    for net in state.problem.nets:
        if net.role != NetRole.SIGNAL:
            continue
        # These nets are deliberately split into compact local wires joined by
        # checked labels.  A global HPWL term would pull their driver toward a
        # remote labelled sink and make placement disagree with routing.
        if prefers_local_labels(state.problem, net.name):
            continue
        points = pin_points[net.name]
        if len(points) < 2:
            continue
        active_nets += 1
        hpwl += max(point.x for point in points) - min(point.x for point in points)
        hpwl += max(point.y for point in points) - min(point.y for point in points)
    hpwl_norm = hpwl / max(1, active_nets * 12)

    port_lead_values: list[tuple[float, str, int]] = []
    for port in state.ports:
        if port.net not in device_pin_points:
            continue
        if state.problem.net(port.net).role != NetRole.SIGNAL:
            continue
        anchors = device_pin_points[port.net]
        if not anchors:
            continue
        distance = min(port.point.manhattan_distance(point) for point in anchors)
        # Two grid units is the normal port-to-gate stub; allow up to four
        # before treating a lead as a visible long-line defect.
        port_lead_values.append((max(0, distance - 4) / 12, port.net, distance))
    port_leads = (
        fmean(value for value, _net, _distance in port_lead_values)
        if port_lead_values
        else 0.0
    )
    longest_port_leads = sorted(
        port_lead_values,
        key=lambda item: (-item[2], item[1]),
    )[:3]
    port_lead_evidence = ", ".join(
        f"{net}={distance}" for _value, net, distance in longest_port_leads
    )

    pmos = [
        placement
        for placement in state.placements
        if placement.device in expected
        and state.problem.primitive(placement.device).kind == DeviceKind.PMOS
    ]
    nmos = [
        placement
        for placement in state.placements
        if placement.device in expected
        and state.problem.primitive(placement.device).kind == DeviceKind.NMOS
    ]
    row_pairs = [
        (p_placement, n_placement)
        for p_placement in pmos
        for n_placement in nmos
        if _is_static_complementary_pair(
            state,
            p_placement,
            n_placement,
        )
        or _is_transmission_gate_pair(state, p_placement, n_placement)
    ]
    row_penalty = sum(
        1.0
        + max(0, p_placement.center.y - n_placement.center.y)
        / max(1, len(state.placements))
        for p_placement, n_placement in row_pairs
        if p_placement.center.y >= n_placement.center.y
    ) / max(1, len(row_pairs))

    gate_positions: dict[str, dict[DeviceKind, list[DevicePlacement]]] = {}
    for placement in state.placements:
        if placement.device not in expected:
            continue
        primitive = state.problem.primitive(placement.device)
        if primitive.kind not in {DeviceKind.NMOS, DeviceKind.PMOS}:
            continue
        gate_positions.setdefault(primitive.net_for("g"), {}).setdefault(
            primitive.kind, []
        ).append(placement)
    alignment_values: list[float] = []
    for kinds in gate_positions.values():
        p_placements = kinds.get(DeviceKind.PMOS, [])
        n_placements = kinds.get(DeviceKind.NMOS, [])
        complementary_pairs = [
            (p_placement, n_placement)
            for p_placement in p_placements
            for n_placement in n_placements
            if _is_static_complementary_pair(state, p_placement, n_placement)
        ]
        if complementary_pairs:
            alignment_values.append(
                min(
                    abs(p_placement.center.x - n_placement.center.x)
                    for p_placement, n_placement in complementary_pairs
                )
                / 6
            )
    alignment = fmean(alignment_values) if alignment_values else 0.0

    wrong_port_side = 0
    for port in state.ports:
        if port.net not in expected_ports:
            continue
        if port.side != infer_port_side(state.problem, port.net):
            wrong_port_side += 1
    port_penalty = wrong_port_side / max(1, len(state.ports))

    center_points = [
        placement.center
        for placement in state.placements
        if placement.device in expected
    ]
    whitespace = 0.0
    aspect_ratio = 0.0
    width = 0
    height = 0
    if center_points:
        width = (
            max(point.x for point in center_points)
            - min(point.x for point in center_points)
            + 3
        )
        height = (
            max(point.y for point in center_points)
            - min(point.y for point in center_points)
            + 3
        )
        target_area = max(1, len(center_points) * 18)
        whitespace = max(0.0, width * height / target_area - 1.0)
        elongation = max(width / max(1, height), height / max(1, width))
        # Publication schematics may be landscape or portrait, but an extreme
        # one-dimensional strip is almost always a failed macro placement.
        aspect_ratio = max(0.0, elongation / 4.0 - 1.0)

    placement_by_device = {
        placement.device: placement
        for placement in state.placements
        if placement.device in expected
    }
    block_shape_values: list[tuple[float, str, int, int]] = []
    for partition in state.partitions:
        block_points = [
            placement_by_device[member].center
            for member in partition.members
            if member in placement_by_device
        ]
        if len(block_points) < 4:
            continue
        block_width = (
            max(point.x for point in block_points)
            - min(point.x for point in block_points)
            + 3
        )
        block_height = (
            max(point.y for point in block_points)
            - min(point.y for point in block_points)
            + 3
        )
        block_elongation = max(
            block_width / max(1, block_height),
            block_height / max(1, block_width),
        )
        block_shape_values.append(
            (
                max(0.0, block_elongation / 3.0 - 1.0),
                partition.name,
                block_width,
                block_height,
            )
        )
    block_shape = (
        fmean(value for value, _name, _width, _height in block_shape_values)
        if block_shape_values
        else 0.0
    )
    worst_block_shapes = sorted(
        block_shape_values,
        key=lambda item: (-item[0], item[1]),
    )[:3]
    block_shape_evidence = ", ".join(
        f"{name}={block_width}x{block_height}"
        for _value, name, block_width, block_height in worst_block_shapes
    )

    return CostReport(
        stage=DrawingStage.PLACE,
        hard_violations=tuple(dict.fromkeys(hard)),
        components=(
            CostComponent("hpwl", hpwl_norm, 0.22, f"physical HPWL={hpwl}"),
            CostComponent(
                "port_leads",
                port_leads,
                0.16,
                port_lead_evidence,
            ),
            CostComponent(
                "block_shape",
                block_shape,
                0.14,
                block_shape_evidence,
            ),
            CostComponent("row_convention", row_penalty, 0.12),
            CostComponent("gate_alignment", alignment, 0.12),
            CostComponent("port_sides", port_penalty, 0.08),
            CostComponent("whitespace", whitespace, 0.06),
            CostComponent(
                "aspect_ratio",
                aspect_ratio,
                0.10,
                f"device bounds={width}x{height}",
            ),
        ),
    )


def evaluate_routing(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
    *,
    require_partition: bool = True,
) -> CostReport:
    """Validate electrical connectivity and score orthogonal route aesthetics."""

    hard = list(
        evaluate_placement(
            state,
            require_partition=require_partition,
        ).hard_violations
    )
    allow_bulk_only_well = rules.enables(DrawingRuleId.BULK_ONLY_WELL_HIDDEN)
    mux_shared_data_nets = set(
        filter(
            None,
            dict(state.annotations).get("mux_shared_data_nets", "").split("|"),
        )
    )
    mux_source_input_nets = set(
        filter(
            None,
            dict(state.annotations).get("mux_source_input_nets", "").split("|"),
        )
    )
    route_by_net = {route.net: route for route in state.routes}
    hidden_by_net = {route.net: set(route.hidden_terminals) for route in state.routes}
    terminal_owners: dict[GridPoint, set[str]] = {}
    all_terminal_owners: dict[GridPoint, set[str]] = {}
    for net in state.problem.nets:
        for label, point in route_pin_points(state, net.name):
            all_terminal_owners.setdefault(point, set()).add(net.name)
            if label in hidden_by_net.get(net.name, set()):
                continue
            terminal_owners.setdefault(point, set()).add(net.name)
    for point, owners in all_terminal_owners.items():
        if len(owners) > 1:
            hard.append(
                f"different-net terminals coincide at {point}: "
                + ", ".join(sorted(owners))
            )
    edge_nets: dict[tuple[GridPoint, GridPoint], set[str]] = {}
    point_nets: dict[GridPoint, set[str]] = {}
    unique_edges_by_net: dict[str, set[tuple[GridPoint, GridPoint]]] = {}
    known_nets = {net.name for net in state.problem.nets}
    route_names = [route.net for route in state.routes]
    duplicate_routes = sorted(
        net for net in set(route_names) if route_names.count(net) > 1
    )
    if duplicate_routes:
        hard.append(f"nets routed more than once: {', '.join(duplicate_routes)}")
    declared_junctions: dict[str, set[GridPoint]] = {}
    label_owners: dict[GridPoint, set[str]] = {}
    total_labels = 0
    total_visible_terminals = 0
    label_substitution_connections = 0
    label_substitution = 0.0

    for route in state.routes:
        if route.net not in known_nets:
            hard.append(f"route references unknown net {route.net}")
        if route.unrouted_terminals:
            hard.append(
                f"unrouted terminals on {route.net}: "
                + ", ".join(route.unrouted_terminals)
            )
        if len(set(route.junctions)) != len(route.junctions):
            hard.append(f"route {route.net} contains duplicate junctions")
        route_terminals = (
            dict(route_pin_points(state, route.net)) if route.net in known_nets else {}
        )
        duplicate_hidden = sorted(
            terminal
            for terminal in set(route.hidden_terminals)
            if route.hidden_terminals.count(terminal) > 1
        )
        if duplicate_hidden:
            hard.append(
                f"route {route.net} hides terminals more than once: "
                + ", ".join(duplicate_hidden)
            )
        unknown_hidden = sorted(set(route.hidden_terminals) - route_terminals.keys())
        if unknown_hidden:
            hard.append(
                f"route {route.net} hides unknown terminals: "
                + ", ".join(unknown_hidden)
            )
        invalid_hidden = sorted(
            terminal
            for terminal in route.hidden_terminals
            if not (
                can_hide_bulk_terminal(state.problem, terminal, route.net)
                and can_hide_bulk_net(
                    state.problem,
                    route.net,
                    allow_bulk_only_well=allow_bulk_only_well,
                )
            )
            and not (
                route.net in known_nets
                and _is_implicit_hidden_port(
                    terminal,
                    route_terminals,
                    set(route.hidden_terminals),
                    has_net_label=any(
                        label.text == route.net for label in route.labels
                    ),
                    allow_bulk_only=can_hide_bulk_net(
                        state.problem,
                        route.net,
                        allow_bulk_only_well=allow_bulk_only_well,
                    ),
                )
            )
        )
        if invalid_hidden:
            hard.append(
                f"route {route.net} illegally hides terminals: "
                + ", ".join(invalid_hidden)
            )
        label_keys = [(label.point, label.text) for label in route.labels]
        duplicate_labels = sorted(
            {key for key in label_keys if label_keys.count(key) > 1}
        )
        if duplicate_labels:
            hard.append(f"route {route.net} contains duplicate labels")
        if any(not label.text.strip() for label in route.labels):
            hard.append(f"route {route.net} contains an empty net label")
        mismatched_labels = sorted(
            {label.text for label in route.labels if label.text != route.net}
        )
        if mismatched_labels:
            hard.append(
                f"route {route.net} has labels that do not name the net: "
                + ", ".join(mismatched_labels)
            )
        for route_label in route.labels:
            label_owners.setdefault(route_label.point, set()).add(route.net)
            foreign_owners = all_terminal_owners.get(route_label.point, set()) - {
                route.net
            }
            if foreign_owners:
                hard.append(
                    f"label for {route.net} touches foreign terminal at "
                    f"{route_label.point}: " + ", ".join(sorted(foreign_owners))
                )
        total_labels += len(route.labels)
        total_visible_terminals += len(
            set(route_terminals) - set(route.hidden_terminals)
        )
        declared_junctions.setdefault(route.net, set()).update(route.junctions)
        net_edges = unique_edges_by_net.setdefault(route.net, set())
        for path in route.paths:
            if len(path.points) < 2:
                hard.append(f"route {route.net} contains an empty path")
                continue
            try:
                expanded = expand_path(path)
            except ValueError as exc:
                hard.append(str(exc))
                continue
            if not expanded:
                hard.append(f"route {route.net} contains a zero-length path")
                continue
            for edge in expanded:
                net_edges.add(edge)
                edge_nets.setdefault(edge, set()).add(route.net)
                point_nets.setdefault(edge[0], set()).add(route.net)
                point_nets.setdefault(edge[1], set()).add(route.net)
                for point in edge:
                    foreign_terminals = terminal_owners.get(point, set()) - {route.net}
                    if foreign_terminals:
                        hard.append(
                            f"wire {route.net} crosses terminal of "
                            + ", ".join(sorted(foreign_terminals))
                            + f" at {point}"
                        )
    for point, owners in label_owners.items():
        if len(owners) > 1:
            hard.append(
                f"different-net labels share point {point}: "
                + ", ".join(sorted(owners))
            )
        for owner in owners:
            foreign_wires = point_nets.get(point, set()) - {owner}
            if foreign_wires:
                hard.append(
                    f"label for {owner} touches foreign wire at {point}: "
                    + ", ".join(sorted(foreign_wires))
                )
    for edge, nets in edge_nets.items():
        if len(nets) > 1:
            hard.append(
                f"different nets share grid edge {edge[0]}->{edge[1]}: "
                + ", ".join(sorted(nets))
            )

    for point, nets in point_nets.items():
        if len(nets) <= 1:
            continue
        if not _is_clean_crossing(point, nets, unique_edges_by_net):
            hard.append(
                f"different nets make an ambiguous contact at {point}: "
                + ", ".join(sorted(nets))
            )
        elif rules.crossing_policy == CrossingPolicy.FORBID:
            hard.append(
                f"rule {DrawingRuleId.NO_PUBLICATION_CROSSINGS} forbids "
                f"different-net crossing at {point}: " + ", ".join(sorted(nets))
            )

    for net_name in known_nets:
        expected_junctions = _junctions_for_edges(
            unique_edges_by_net.get(net_name, set())
        )
        declared = declared_junctions.get(net_name, set())
        missing_junctions = sorted(expected_junctions - declared)
        extra_junctions = sorted(declared - expected_junctions)
        if missing_junctions:
            hard.append(f"route {net_name} is missing junctions: {missing_junctions}")
        if extra_junctions:
            hard.append(f"route {net_name} has invalid junctions: {extra_junctions}")

    device_centers = {
        placement.center: placement.device for placement in state.placements
    }
    for point, nets in point_nets.items():
        device = device_centers.get(point)
        if device is not None:
            hard.append(f"wire for {', '.join(sorted(nets))} crosses symbol {device}")

    route_length = 0
    detour_values: list[float] = []
    for net in state.problem.nets:
        pins = route_pin_points(state, net.name)
        net_route = route_by_net.get(net.name)
        hidden = set(net_route.hidden_terminals) if net_route is not None else set()
        visible_pins = tuple(
            (label, point) for label, point in pins if label not in hidden
        )
        unique_pin_points = tuple(
            dict.fromkeys(point for _label, point in visible_pins)
        )
        net_edges = unique_edges_by_net.get(net.name, set())
        physical_graph: nx.Graph[GridPoint] = nx.Graph()
        physical_graph.add_edges_from(net_edges)
        pin_point_set = set(unique_pin_points)
        label_points = (
            {label.point for label in net_route.labels}
            if net_route is not None
            else set()
        )
        for component in nx.connected_components(physical_graph):
            if component.isdisjoint(pin_point_set | label_points):
                hard.append(f"net {net.name} has a floating route component")
        if net_route is not None:
            attached_points = set(physical_graph.nodes) | pin_point_set
            for route_label in net_route.labels:
                if route_label.point not in attached_points:
                    hard.append(
                        f"net {net.name} has a detached label at {route_label.point}"
                    )
        allowed_leaves = pin_point_set | label_points
        dangling_leaves = sorted(
            point
            for point, degree in physical_graph.degree
            if degree == 1 and point not in allowed_leaves
        )
        if dangling_leaves:
            hard.append(
                f"net {net.name} has dangling wire endpoints: {dangling_leaves}"
            )
        device_terminals = tuple(
            terminal
            for terminal, _point in visible_pins
            if not terminal.startswith("port:")
        )
        hybrid_gate_labels = (
            net_route is not None
            and bool(net_route.paths)
            and supports_hybrid_gate_labels(state.problem, net.name)
            and any(
                label.point == point
                for label in net_route.labels
                for terminal, point in pins
                if terminal.startswith("port:")
            )
        )
        complete_gate_labels = (
            net_route is not None
            and supports_hybrid_gate_labels(state.problem, net.name)
            and any(
                label.point == point
                for label in net_route.labels
                for terminal, point in pins
                if terminal.startswith("port:")
            )
            and all(
                any(label.point == point for label in net_route.labels)
                for terminal, point in pins
                if not terminal.startswith("port:")
            )
        )
        preferred_label_net = bool(device_terminals) and (
            prefers_local_labels(state.problem, net.name)
            or hybrid_gate_labels
            or complete_gate_labels
            or net.role in {NetRole.POWER, NetRole.GROUND}
            or (
                rules.enables(DrawingRuleId.SHARED_MUX_DATA_LABELS)
                and net.name in mux_shared_data_nets
            )
            or (
                rules.enables(DrawingRuleId.MUX_SOURCE_INPUT_LABELS)
                and net.name in mux_source_input_nets
            )
        )
        hidden_port_count = sum(terminal.startswith("port:") for terminal in hidden)
        effective_pin_count = len(unique_pin_points) + hidden_port_count
        if effective_pin_count >= 2 and not preferred_label_net:
            required_connections = effective_pin_count - 1
            if net_route is not None and net_route.labels:
                pin_graph = physical_graph.copy()
                pin_graph.add_nodes_from(unique_pin_points)
                pin_components = sum(
                    not component.isdisjoint(pin_point_set)
                    for component in nx.connected_components(pin_graph)
                )
                substituted_connections = min(
                    required_connections,
                    max(0, pin_components + hidden_port_count - 1),
                )
                label_substitution_connections += substituted_connections
                if substituted_connections:
                    substitution_ratio = substituted_connections / required_connections
                    label_substitution += 0.75 + 0.25 * substitution_ratio
        if len(unique_pin_points) < 2:
            route_length += len(net_edges)
            continue
        if net_route is None:
            hard.append(f"net {net.name} has no route")
            continue

        graph: nx.Graph[GridPoint | str] = nx.Graph()
        graph.add_edges_from(net_edges)
        for route_label in net_route.labels:
            graph.add_edge(route_label.point, f"label:{route_label.text}")
        root = unique_pin_points[0]
        for label, point in visible_pins[1:]:
            if root == point:
                continue
            if (
                root not in graph
                or point not in graph
                or not nx.has_path(graph, root, point)
            ):
                hard.append(f"net {net.name} does not connect {label}")
        length = len(net_edges)
        route_length += length
        reference = _manhattan_mst_length(unique_pin_points)
        detour_values.append(max(0.0, length / max(1, reference) - 1.0))

    bends = sum(_graph_bend_count(edges) for edges in unique_edges_by_net.values())
    cycles = sum(_graph_cycle_count(edges) for edges in unique_edges_by_net.values())
    reciprocal_pairs = _reciprocal_inverter_net_pairs(state.problem)
    crossing_points = {
        point: nets for point, nets in point_nets.items() if len(nets) > 1
    }
    latch_crossing_points = {
        point
        for point, nets in crossing_points.items()
        if frozenset(nets) in reciprocal_pairs
        and _is_clean_crossing(point, nets, unique_edges_by_net)
    }
    latch_crossings = len(latch_crossing_points)
    crossings = len(crossing_points)
    unrelated_crossings = crossings - latch_crossings
    external_state_tracks = {
        state.port(net).point.y
        for pair in reciprocal_pairs
        for net in pair
        if state.problem.net(net).is_port
    }
    data_lane_crossings = sum(
        point.y in external_state_tracks for point in latch_crossing_points
    )
    active_nets = _active_net_count(state)
    length_norm = route_length / max(1, len(state.problem.primitives) * 16)
    bends_norm = bends / (2 * active_nets)
    lane_overlap_penalty = (
        data_lane_crossings
        if rules.enables(DrawingRuleId.SEPARATE_DATA_FEEDBACK_LANES)
        else 0
    )
    crossing_norm = (unrelated_crossings + lane_overlap_penalty) / active_nets
    detour = fmean(detour_values) if detour_values else 0.0
    redundancy = cycles / active_nets
    label_ratio = total_labels / max(1, total_visible_terminals)

    return CostReport(
        stage=DrawingStage.ROUTE,
        hard_violations=tuple(dict.fromkeys(hard)),
        components=(
            CostComponent("detour", detour, 0.27),
            CostComponent(
                "crossings",
                crossing_norm,
                0.23,
                f"crossings={crossings}, latch={latch_crossings}, "
                f"unrelated={unrelated_crossings}, data_lane={data_lane_crossings}",
            ),
            CostComponent("bends", bends_norm, 0.18, f"bends={bends}"),
            CostComponent(
                "wire_length", length_norm, 0.17, f"grid edges={route_length}"
            ),
            CostComponent("redundancy", redundancy, 0.05, f"route cycles={cycles}"),
            CostComponent("net_labels", label_ratio, 0.10, f"labels={total_labels}"),
            CostComponent(
                "label_substitution",
                label_substitution,
                0.35,
                f"non-gate virtual connections={label_substitution_connections}",
            ),
        ),
    )


def evaluate_tidy(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
    *,
    require_partition: bool = True,
) -> CostReport:
    """Score final polish while retaining routing legality as a hard gate."""

    routing = evaluate_routing(
        state,
        rules,
        require_partition=require_partition,
    )
    edges_by_net: dict[str, set[tuple[GridPoint, GridPoint]]] = {}
    for route in state.routes:
        net_edges = edges_by_net.setdefault(route.net, set())
        for path in route.paths:
            try:
                net_edges.update(expand_path(path))
            except ValueError:
                continue
    cycle_count = sum(_graph_cycle_count(edges) for edges in edges_by_net.values())
    doglegs = sum(_short_run_count(edges) for edges in edges_by_net.values())
    text_conflicts = presentation_conflicts(state)
    label_clutter = text_conflicts.total / max(1, text_conflicts.text_items)
    bounds = state.presentation_bounds
    whitespace = 0.0
    if bounds is not None and state.placements:
        target_area = max(1, len(state.placements) * 30)
        whitespace = max(0.0, bounds.width * bounds.height / target_area - 1.0)
    active_nets = _active_net_count(state)
    return CostReport(
        stage=DrawingStage.TIDY,
        hard_violations=routing.hard_violations,
        components=(
            CostComponent("route_cycles", cycle_count / active_nets, 0.25),
            CostComponent("short_doglegs", doglegs / (2 * active_nets), 0.20),
            CostComponent("canvas_whitespace", whitespace, 0.15),
            CostComponent(
                "label_clutter",
                label_clutter,
                0.20,
                text_conflicts.evidence,
            ),
            CostComponent("route_polish", routing.total, 0.20),
        ),
    )


def evaluate_scene_placement(state: SchematicState) -> CostReport:
    """Evaluate a realized visual-program scene without legacy partitions."""

    return evaluate_placement(state, require_partition=False)


def evaluate_scene_routing(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Validate routed scene geometry without requiring disjoint partitions."""

    return evaluate_routing(state, rules, require_partition=False)


def evaluate_scene_tidy(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Validate and score a polished scene without legacy partitions."""

    return evaluate_tidy(state, rules, require_partition=False)


def evaluate_stage(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Dispatch to the cost model for ``state.stage``."""

    if state.stage == DrawingStage.PARTITION:
        return evaluate_partition(state)
    if state.stage == DrawingStage.PLACE:
        return evaluate_placement(state)
    if state.stage == DrawingStage.ROUTE:
        return evaluate_routing(state, rules)
    if state.stage == DrawingStage.TIDY:
        return evaluate_tidy(state, rules)
    return CostReport(stage=DrawingStage.INPUT, components=())


def score_partition(
    state: SchematicState,
    cost_model: AestheticCostModel,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Score partition aesthetics while retaining core partition legality."""

    del rules
    return _with_soft_components(
        evaluate_partition(state),
        cost_model.partition_components(state),
    )


def score_placement(
    state: SchematicState,
    cost_model: AestheticCostModel,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Score placement aesthetics while retaining core placement legality."""

    del rules
    return _with_soft_components(
        evaluate_placement(state),
        cost_model.placement_components(state),
    )


def score_routing(
    state: SchematicState,
    cost_model: AestheticCostModel,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Score routing aesthetics while retaining core routing legality."""

    return _with_soft_components(
        evaluate_routing(state, rules),
        cost_model.routing_components(state),
    )


def score_tidy(
    state: SchematicState,
    cost_model: AestheticCostModel,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> CostReport:
    """Score tidy aesthetics while retaining core final legality."""

    return _with_soft_components(
        evaluate_tidy(state, rules),
        cost_model.tidy_components(state),
    )


def _with_soft_components(
    core: CostReport,
    components: tuple[CostComponent, ...],
) -> CostReport:
    """Attach a well-formed custom objective without altering core legality."""

    names = [component.name for component in components]
    if any(not name.strip() for name in names):
        raise ValueError("cost component names must be non-empty")
    if len(names) != len(set(names)):
        raise ValueError("cost component names must be unique within a stage")
    for component in components:
        if not math.isfinite(component.value) or component.value < 0:
            raise ValueError(
                f"cost component {component.name!r} value must be finite and >= 0"
            )
        if not math.isfinite(component.weight) or component.weight < 0:
            raise ValueError(
                f"cost component {component.name!r} weight must be finite and >= 0"
            )
    return replace(core, components=tuple(components))


def evaluate_quality(
    state: SchematicState,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> QualityReport:
    """Recompute a final legality verdict and human-facing aesthetic score."""

    return _quality_from_reports(
        state,
        (
            evaluate_partition(state),
            evaluate_placement(state),
            evaluate_routing(state, rules),
            evaluate_tidy(state, rules),
        ),
    )


def evaluate_quality_with_model(
    state: SchematicState,
    cost_model: AestheticCostModel,
    rules: DrawingRuleSet = IEEE_PUBLICATION_RULES,
) -> QualityReport:
    """Evaluate quality with custom soft costs and immutable core legality."""

    return _quality_from_reports(
        state,
        (
            score_partition(state, cost_model, rules),
            score_placement(state, cost_model, rules),
            score_routing(state, cost_model, rules),
            score_tidy(state, cost_model, rules),
        ),
    )


def _quality_from_reports(
    state: SchematicState, reports: tuple[CostReport, ...]
) -> QualityReport:
    hard = tuple(
        dict.fromkeys(
            violation for report in reports for violation in report.hard_violations
        )
    )
    dimension_names = ("structure", "placement", "routing", "polish")
    dimension_scores = tuple(
        max(0.0, min(100.0, 100.0 / (1.0 + 1.5 * report.total))) for report in reports
    )
    dimensions = tuple(zip(dimension_names, dimension_scores, strict=True))
    if hard:
        score = 0.0
        status = "FAIL"
    else:
        weights = (0.20, 0.25, 0.40, 0.15)
        score = 100.0
        for dimension_score, weight in zip(dimension_scores, weights, strict=True):
            score *= max(0.01, dimension_score / 100.0) ** weight
        status = "PASS"
    grade = _quality_grade(score)
    confidence = _evaluation_confidence(state)
    return QualityReport(
        electrical_status=status,
        score=round(score, 2),
        grade=grade,
        confidence=confidence,
        dimensions=tuple((name, round(value, 2)) for name, value in dimensions),
        hard_violations=hard,
        reports=reports,
    )


def _evaluation_confidence(state: SchematicState) -> float:
    """Estimate how well the built-in aesthetic model covers this topology.

    This is deliberately a coverage indicator, not another quality score.  A
    recognized simple motif receives high confidence; fallback placement,
    larger cells, and incomplete route coverage reduce it.
    """

    primitive_count = len(state.problem.primitives)
    if primitive_count == 0:
        return 0.0

    placement_style = dict(state.annotations).get("placement_style", "")
    known_style_confidence = {
        "series-parallel": 0.96,
        "transmission-gate": 0.96,
        "compound-motifs": 0.82,
        "cmos-row-fallback": 0.62,
    }.get(placement_style)
    if known_style_confidence is not None:
        style_confidence = known_style_confidence
    elif primitive_count <= 4:
        style_confidence = 0.92
    elif primitive_count <= 6:
        style_confidence = 0.72
    else:
        style_confidence = 0.52
    size_factor = 1.0 / (1.0 + 0.04 * max(0, primitive_count - 6))

    known_nets = {net.name for net in state.problem.nets}
    routed_nets = {route.net for route in state.routes if route.net in known_nets}
    route_coverage = len(routed_nets) / max(1, len(known_nets))
    checkpoint_factor = 0.75 + 0.25 * route_coverage

    confidence = style_confidence * size_factor * checkpoint_factor
    return round(max(0.0, min(0.99, confidence)), 2)


def simplify_path(path: WirePath) -> WirePath:
    """Remove zero-length, repeated, and collinear interior points."""

    points: list[GridPoint] = []
    for point in path.points:
        if points and point == points[-1]:
            continue
        if point in points:
            cycle_start = points.index(point)
            points = points[: cycle_start + 1]
            continue
        points.append(point)

    changed = True
    while changed and len(points) >= 3:
        changed = False
        compact: list[GridPoint] = [points[0]]
        for index in range(1, len(points) - 1):
            before = compact[-1]
            current = points[index]
            after = points[index + 1]
            if (before.x == current.x == after.x) or (before.y == current.y == after.y):
                changed = True
                continue
            compact.append(current)
        compact.append(points[-1])
        points = compact
    return WirePath(points=tuple(points))


def _active_net_count(state: SchematicState) -> int:
    """Return a geometry-independent denominator for routing normalization."""

    hidden_by_net = {route.net: set(route.hidden_terminals) for route in state.routes}
    return max(
        1,
        sum(
            len(
                {
                    point
                    for terminal, point in route_pin_points(state, net.name)
                    if terminal not in hidden_by_net.get(net.name, set())
                }
            )
            >= 2
            for net in state.problem.nets
        ),
    )


def _is_static_complementary_pair(
    state: SchematicState,
    p_placement: DevicePlacement,
    n_placement: DevicePlacement,
) -> bool:
    """Return whether placements form one supply-complementary static pair."""

    pmos = state.problem.primitive(p_placement.device)
    nmos = state.problem.primitive(n_placement.device)
    return _primitives_form_static_pair(state.problem, pmos, nmos)


def _primitives_form_static_pair(
    problem: SchematicProblem,
    pmos: Primitive,
    nmos: Primitive,
) -> bool:
    """Return whether primitives form one supply-complementary static pair."""

    if pmos.net_for("g") != nmos.net_for("g"):
        return False
    p_diffusion = {pmos.net_for("d"), pmos.net_for("s")}
    n_diffusion = {nmos.net_for("d"), nmos.net_for("s")}
    common = p_diffusion & n_diffusion
    return (
        any(problem.net(net).role == NetRole.SIGNAL for net in common)
        and any(problem.net(net).role == NetRole.POWER for net in p_diffusion)
        and any(problem.net(net).role == NetRole.GROUND for net in n_diffusion)
    )


def _reciprocal_inverter_net_pairs(
    problem: SchematicProblem,
) -> frozenset[frozenset[str]]:
    """Return state-net pairs coupled by two reciprocal static inverters."""

    pmos = tuple(
        primitive
        for primitive in problem.primitives
        if primitive.kind == DeviceKind.PMOS
    )
    nmos = tuple(
        primitive
        for primitive in problem.primitives
        if primitive.kind == DeviceKind.NMOS
    )
    relations: set[tuple[str, str]] = set()
    for p_device in pmos:
        for n_device in nmos:
            if p_device.net_for("g") != n_device.net_for("g"):
                continue
            common = {
                p_device.net_for("d"),
                p_device.net_for("s"),
            } & {
                n_device.net_for("d"),
                n_device.net_for("s"),
            }
            for output in common:
                if problem.net(output).role != NetRole.SIGNAL:
                    continue
                p_other = {
                    p_device.net_for("d"),
                    p_device.net_for("s"),
                } - {output}
                n_other = {
                    n_device.net_for("d"),
                    n_device.net_for("s"),
                } - {output}
                if (
                    len(p_other) == 1
                    and len(n_other) == 1
                    and problem.net(next(iter(p_other))).role == NetRole.POWER
                    and problem.net(next(iter(n_other))).role == NetRole.GROUND
                ):
                    relations.add((p_device.net_for("g"), output))
    return frozenset(
        frozenset((input_net, output_net))
        for input_net, output_net in relations
        if (output_net, input_net) in relations
    )


def _is_transmission_gate_pair(
    state: SchematicState,
    p_placement: DevicePlacement,
    n_placement: DevicePlacement,
) -> bool:
    """Return whether placements are the PMOS/NMOS of one pass gate."""

    pmos = state.problem.primitive(p_placement.device)
    nmos = state.problem.primitive(n_placement.device)
    return _primitives_form_transmission_gate(pmos, nmos)


def _primitives_form_transmission_gate(
    pmos: Primitive,
    nmos: Primitive,
) -> bool:
    """Return whether primitives share both pass-gate diffusion endpoints."""

    endpoints = {pmos.net_for("d"), pmos.net_for("s")}
    return len(endpoints) == 2 and endpoints == {
        nmos.net_for("d"),
        nmos.net_for("s"),
    }


def _graph_bend_count(edges: set[tuple[GridPoint, GridPoint]]) -> int:
    """Count unambiguous corners in a net's union-edge graph."""

    neighbors: dict[GridPoint, set[GridPoint]] = {}
    for left, right in edges:
        neighbors.setdefault(left, set()).add(right)
        neighbors.setdefault(right, set()).add(left)
    return sum(
        len(adjacent) == 2
        and len({"h" if point.y == item.y else "v" for item in adjacent}) == 2
        for point, adjacent in neighbors.items()
    )


def _graph_cycle_count(edges: set[tuple[GridPoint, GridPoint]]) -> int:
    """Return the cycle rank of a net's union-edge graph."""

    if not edges:
        return 0
    graph: nx.Graph[GridPoint] = nx.Graph()
    graph.add_edges_from(edges)
    return (
        graph.number_of_edges()
        - graph.number_of_nodes()
        + nx.number_connected_components(graph)
    )


def _short_run_count(edges: set[tuple[GridPoint, GridPoint]]) -> int:
    """Count unit-length maximal collinear runs in union geometry."""

    horizontal: dict[int, set[int]] = {}
    vertical: dict[int, set[int]] = {}
    for left, right in edges:
        if left.y == right.y:
            horizontal.setdefault(left.y, set()).add(min(left.x, right.x))
        else:
            vertical.setdefault(left.x, set()).add(min(left.y, right.y))
    return sum(
        _unit_length_run_count(starts)
        for starts in (*horizontal.values(), *vertical.values())
    )


def _unit_length_run_count(starts: set[int]) -> int:
    count = 0
    previous: int | None = None
    run_length = 0
    for start in sorted(starts):
        if previous is None or start != previous + 1:
            if run_length == 1:
                count += 1
            run_length = 1
        else:
            run_length += 1
        previous = start
    if run_length == 1:
        count += 1
    return count


def _manhattan_mst_length(points: tuple[GridPoint, ...]) -> int:
    if len(points) < 2:
        return 0
    remaining = set(points[1:])
    tree = {points[0]}
    total = 0
    while remaining:
        distance, point = min(
            (source.manhattan_distance(target), target)
            for source in tree
            for target in remaining
        )
        total += distance
        tree.add(point)
        remaining.remove(point)
    return total


def _junctions_for_edges(
    edges: set[tuple[GridPoint, GridPoint]],
) -> set[GridPoint]:
    neighbors: dict[GridPoint, set[GridPoint]] = {}
    for left, right in edges:
        neighbors.setdefault(left, set()).add(right)
        neighbors.setdefault(right, set()).add(left)
    return {point for point, adjacent in neighbors.items() if len(adjacent) > 2}


def _is_clean_crossing(
    point: GridPoint,
    nets: set[str],
    edges_by_net: dict[str, set[tuple[GridPoint, GridPoint]]],
) -> bool:
    if len(nets) != 2:
        return False
    directions: set[str] = set()
    for net in nets:
        neighbors: set[GridPoint] = set()
        for left, right in edges_by_net.get(net, set()):
            if left == point:
                neighbors.add(right)
            elif right == point:
                neighbors.add(left)
        if len(neighbors) != 2:
            return False
        first, second = tuple(neighbors)
        if first.x == point.x == second.x:
            directions.add("vertical")
        elif first.y == point.y == second.y:
            directions.add("horizontal")
        else:
            return False
    return directions == {"horizontal", "vertical"}


def _is_implicit_hidden_port(
    terminal: str,
    route_terminals: dict[str, GridPoint],
    hidden: set[str],
    *,
    has_net_label: bool,
    allow_bulk_only: bool,
) -> bool:
    """Allow a port represented by net labels or used only for device bulks."""

    if not terminal.startswith("port:"):
        return False
    if has_net_label:
        return True
    if not allow_bulk_only:
        return False
    device_terminals = [
        label for label in route_terminals if not label.startswith("port:")
    ]
    return bool(device_terminals) and all(
        label.endswith(".b") and label in hidden for label in device_terminals
    )


def _quality_grade(score: float) -> str:
    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    if score >= 40:
        return "D"
    return "F"

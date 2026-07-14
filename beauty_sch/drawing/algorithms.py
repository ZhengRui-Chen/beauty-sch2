"""Deterministic baseline algorithms for every drawing stage.

The implementations are intentionally modest but complete: each stage has a
simple reference algorithm and a stronger alternative behind the same typed
contract.  This makes later KL/spectral partitioners, ILP placers, negotiated
routers, or learned cost models additive rather than architectural rewrites.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace

import networkx as nx

from beauty_sch.cdl import DeviceKind, NetRole
from beauty_sch.drawing.contracts import StageContext
from beauty_sch.drawing.costs import (
    CostReport,
    score_placement,
    score_routing,
    score_tidy,
    simplify_path,
)
from beauty_sch.drawing.diffusion import (
    ComplementaryDiffusionPair,
    decompose_cmos_block,
    layout_diffusion_topology,
)
from beauty_sch.drawing.ir import (
    DevicePlacement,
    DrawingNet,
    DrawingStage,
    GridBounds,
    GridPoint,
    NetLabel,
    NetRoute,
    Orientation,
    Partition,
    PortPlacement,
    PortSide,
    Primitive,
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
    CrossingPolicy,
    DrawingRuleId,
    DrawingRuleSet,
    GeometryProfile,
)
from beauty_sch.drawing.structure import (
    StructuralAnalysis,
    StructuralBlock,
    analyze_structure,
)


@dataclass(frozen=True, slots=True)
class FlatPartitioner:
    """Reference partitioner that keeps the whole cell in one group."""

    name: str = "flat"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Put every primitive in one deterministic partition."""

        members = tuple(
            sorted(primitive.name for primitive in state.problem.primitives)
        )
        result = replace(
            state,
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            partitions=(Partition(name="P0", members=members),) if members else (),
            placements=(),
            ports=(),
            routes=(),
        )
        context.emit(
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class ConnectivityPartitioner:
    """Weighted signal-connectivity community partitioner with size legalization."""

    max_partition_size: int = 6
    name: str = "connectivity"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Cluster primitives while ignoring global supply-net fanout."""

        if self.max_partition_size <= 0:
            raise ValueError("max_partition_size must be > 0")
        semantic = _semantic_dff_partitions(state, context.rules)
        if semantic is not None:
            result = replace(
                state,
                stage=DrawingStage.PARTITION,
                algorithm=self.name,
                partitions=semantic,
                placements=(),
                ports=(),
                routes=(),
            ).with_annotation("partition_style", "master-slave-dff")
            context.emit(
                stage=DrawingStage.PARTITION,
                algorithm=self.name,
                iteration=0,
                state=result,
            )
            return result
        semantic = _semantic_tg_mux_partitions(state, context.rules)
        if semantic is not None:
            result = replace(
                state,
                stage=DrawingStage.PARTITION,
                algorithm=self.name,
                partitions=semantic,
                placements=(),
                ports=(),
                routes=(),
            ).with_annotation("partition_style", "parallel-tg-mux")
            context.emit(
                stage=DrawingStage.PARTITION,
                algorithm=self.name,
                iteration=0,
                state=result,
            )
            return result
        graph: nx.Graph[str] = nx.Graph()
        graph.add_nodes_from(
            sorted(primitive.name for primitive in state.problem.primitives)
        )
        for net in state.problem.nets:
            if net.role != NetRole.SIGNAL:
                continue
            touching = sorted(
                primitive.name
                for primitive in state.problem.primitives
                if any(pin.net == net.name for pin in primitive.pins)
            )
            if len(touching) < 2:
                continue
            weight = (1.5 if net.is_port else 1.0) / max(1, len(touching) - 1)
            for left, right in itertools.combinations(touching, 2):
                old_weight = graph.get_edge_data(left, right, {}).get("weight", 0.0)
                graph.add_edge(left, right, weight=float(old_weight) + weight)

        communities: list[set[str]]
        if graph.number_of_nodes() == 0:
            communities = []
        elif graph.number_of_edges() == 0:
            communities = [{node} for node in sorted(graph.nodes)]
        else:
            raw = nx.community.greedy_modularity_communities(graph, weight="weight")
            communities = [set(community) for community in raw]

        legalized: list[tuple[str, ...]] = []
        for community in sorted(communities, key=lambda group: min(group)):
            ordered = sorted(
                community,
                key=lambda name: _primitive_order_key(
                    state, state.problem.primitive(name)
                ),
            )
            for start in range(0, len(ordered), self.max_partition_size):
                legalized.append(
                    tuple(ordered[start : start + self.max_partition_size])
                )

        partitions = tuple(
            Partition(name=f"P{index}", members=members)
            for index, members in enumerate(legalized)
        )
        result = replace(
            state,
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            partitions=partitions,
            placements=(),
            ports=(),
            routes=(),
        )
        context.emit(
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class StructuralPartitioner:
    """Partition recognized motifs and residual logic into macro blocks."""

    name: str = "structural"

    def partition(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Produce semantic blocks when analysis has meaningful coverage."""

        semantic = _semantic_dff_partitions(state, context.rules)
        if semantic is None:
            semantic = _semantic_tg_mux_partitions(state, context.rules)
        if semantic is not None:
            partitions = semantic
            summary = "recognized-template"
            coverage = 1.0
        else:
            analysis = analyze_structure(state)
            if len(state.problem.primitives) < 8 or analysis.coverage < 0.20:
                fallback = ConnectivityPartitioner().partition(state, context)
                result = replace(fallback, algorithm=self.name)
                result = result.with_annotation(
                    "partition_style", "connectivity-fallback"
                ).with_annotation("structure_coverage", f"{analysis.coverage:.3f}")
                context.emit(
                    stage=DrawingStage.PARTITION,
                    algorithm=self.name,
                    iteration=0,
                    state=result,
                )
                return result
            partitions = analysis.partitions
            summary = analysis.summary()
            coverage = analysis.coverage
        result = replace(
            state,
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            partitions=partitions,
            placements=(),
            ports=(),
            routes=(),
        ).with_annotation("partition_style", "structural-blocks")
        result = result.with_annotation(
            "structure_coverage", f"{coverage:.3f}"
        ).with_annotation("structure_summary", summary)
        context.emit(
            stage=DrawingStage.PARTITION,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class CmosRowPlacer:
    """Place PMOS above NMOS and align devices sharing a gate column."""

    column_spacing: int = 5
    partition_gap: int = 3
    name: str = "cmos-row"

    def place(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Create a conventional integer-grid standard-cell schematic layout."""

        if self.column_spacing < 3:
            raise ValueError("column_spacing must be >= 3")
        partitions = state.partitions
        if not partitions and state.problem.primitives:
            partitions = (
                Partition(
                    name="P0",
                    members=tuple(
                        sorted(primitive.name for primitive in state.problem.primitives)
                    ),
                ),
            )

        placements: list[DevicePlacement] = []
        x_cursor = 4
        for partition in partitions:
            primitives = [state.problem.primitive(name) for name in partition.members]
            gate_groups: dict[str, list[Primitive]] = defaultdict(list)
            for primitive in primitives:
                gate = (
                    primitive.net_for("g")
                    if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}
                    else f"~{primitive.name}"
                )
                gate_groups[gate].append(primitive)

            ordered_gates = sorted(
                gate_groups,
                key=lambda gate: _gate_order_key(state, gate),
            )
            for gate in ordered_gates:
                group = gate_groups[gate]
                pmos = sorted(
                    (item for item in group if item.kind == DeviceKind.PMOS),
                    key=lambda item: item.name,
                )
                nmos = sorted(
                    (item for item in group if item.kind == DeviceKind.NMOS),
                    key=lambda item: item.name,
                )
                diodes = sorted(
                    (item for item in group if item.kind == DeviceKind.DIODE),
                    key=lambda item: item.name,
                )
                columns = max(len(pmos), len(nmos), len(diodes), 1)
                for index in range(columns):
                    x = x_cursor + index * self.column_spacing
                    if index < len(pmos):
                        primitive = pmos[index]
                        placements.append(
                            DevicePlacement(
                                device=primitive.name,
                                center=GridPoint(x, 4),
                                orientation=_preferred_orientation(state, primitive),
                            )
                        )
                    if index < len(nmos):
                        primitive = nmos[index]
                        placements.append(
                            DevicePlacement(
                                device=primitive.name,
                                center=GridPoint(x, 10),
                                orientation=_preferred_orientation(state, primitive),
                            )
                        )
                    if index < len(diodes):
                        primitive = diodes[index]
                        placements.append(
                            DevicePlacement(
                                device=primitive.name,
                                center=GridPoint(x, 7),
                            )
                        )
                x_cursor += columns * self.column_spacing
            x_cursor += self.partition_gap

        placements.sort(key=lambda item: item.device)
        max_x = max((placement.center.x for placement in placements), default=4)
        ports = _place_ports(
            state,
            right_x=max_x + 3,
            placements=tuple(placements),
        )
        result = replace(
            state,
            stage=DrawingStage.PLACE,
            algorithm=self.name,
            partitions=partitions,
            placements=tuple(placements),
            ports=ports,
            routes=(),
        )
        context.emit(
            stage=DrawingStage.PLACE,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class TopologyPlacer:
    """Draw simple series/parallel CMOS networks by diffusion topology."""

    name: str = "topology"

    def place(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Use conventional gate shapes, falling back to aligned CMOS rows."""

        base = CmosRowPlacer().place(
            state,
            StageContext(
                seed=context.seed,
                cost_model=context.cost_model,
                rules=context.rules,
            ),
        )
        placements = _transmission_gate_placements(state, context.rules)
        presentation = "transmission-gate"
        if placements is None:
            placements = _static_cmos_placements(state, context.rules.geometry)
            presentation = "series-parallel"
        if placements is None:
            placements = _compound_motif_placements(state, context.rules)
            presentation = "compound-motifs"
        if placements is None:
            if dict(state.annotations).get("partition_style") == "structural-blocks":
                placements = _structured_cmos_placements(state, context.rules)
            presentation = (
                "structured-blocks" if placements is not None else "cmos-row-fallback"
            )
        if placements is None:
            placements = base.placements

        max_x = max((placement.center.x for placement in placements), default=4)
        max_y = max((placement.center.y for placement in placements), default=11)
        ports = _place_ports(
            state,
            right_x=max_x + 3,
            bottom_y=max_y + 3,
            placements=placements,
        )
        ports = _apply_structural_port_rules(
            state,
            placements,
            ports,
            context.rules,
        )
        result = replace(
            base,
            stage=DrawingStage.PLACE,
            algorithm=self.name,
            placements=placements,
            ports=ports,
            routes=(),
        ).with_annotation("placement_style", presentation)
        if presentation == "compound-motifs":
            mux_tree = _tg_mux_tree_motif(state)
            if mux_tree is not None:
                mux_tree_template = _place_tg_mux_tree(
                    mux_tree,
                    state,
                    context.rules,
                )
                if mux_tree_template == placements:
                    result = result.with_annotation(
                        "placement_template",
                        "tg-mux-tree",
                    )
            mux_bank = _tg_mux_bank_motif(state)
            if mux_bank is not None:
                mux_template = _place_tg_mux_bank(mux_bank, context.rules)
                if mux_template == placements:
                    source_inputs = tuple(
                        net
                        for net in state.problem.ports
                        if any(net in source.inputs for source in mux_bank.data_sources)
                    )
                    result = result.with_annotation(
                        "placement_template",
                        "tg-mux-bank",
                    ).with_annotation(
                        "mux_shared_data_nets",
                        "|".join(mux_bank.lanes[0].data_key),
                    )
                    if source_inputs:
                        result = result.with_annotation(
                            "mux_source_input_nets",
                            "|".join(source_inputs),
                        )
        context.emit(
            stage=DrawingStage.PLACE,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class AnnealingPlacer:
    """Seeded local optimizer over the deterministic CMOS row placement."""

    iterations: int = 240
    name: str = "annealing"

    def place(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Improve wire length while retaining row and grid conventions."""

        if self.iterations < 0:
            raise ValueError("iterations must be >= 0")
        base = CmosRowPlacer().place(
            state,
            StageContext(
                seed=context.seed,
                cost_model=context.cost_model,
                rules=context.rules,
            ),
        )
        rng = random.Random(context.seed)
        current = base
        current_report = score_placement(current, context.cost_model)
        best = current
        best_report = current_report

        candidate_pairs: list[tuple[int, int]] = []
        for left_index, left in enumerate(base.placements):
            left_kind = base.problem.primitive(left.device).kind
            for right_index in range(left_index + 1, len(base.placements)):
                right = base.placements[right_index]
                if base.problem.primitive(right.device).kind == left_kind:
                    candidate_pairs.append((left_index, right_index))

        for iteration in range(1, self.iterations + 1):
            if not candidate_pairs:
                break
            left_index, right_index = rng.choice(candidate_pairs)
            proposal_placements = list(current.placements)
            left = proposal_placements[left_index]
            right = proposal_placements[right_index]
            proposal_placements[left_index] = replace(left, center=right.center)
            proposal_placements[right_index] = replace(right, center=left.center)
            proposal = replace(current, placements=tuple(proposal_placements))
            report = score_placement(proposal, context.cost_model)
            temperature = max(0.01, 1.0 - iteration / max(1, self.iterations))
            delta = report.total - current_report.total
            legal = not report.hard_violations
            accept = legal and (
                delta <= 0 or rng.random() < math.exp(-delta / temperature)
            )
            if accept:
                current = proposal
                current_report = report
            if report.selection_key < best_report.selection_key:
                best = proposal
                best_report = report
                context.emit(
                    stage=DrawingStage.PLACE,
                    algorithm=self.name,
                    iteration=iteration,
                    state=replace(best, algorithm=self.name),
                )

        return replace(best, stage=DrawingStage.PLACE, algorithm=self.name)


@dataclass(frozen=True, slots=True)
class ManhattanRouter:
    """Length-first obstacle-aware Manhattan grid router."""

    use_net_labels: bool = True
    hide_bulk: bool = True
    name: str = "manhattan"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Minimize path length while still honoring obstacles and net ownership."""

        routed = AStarRouter(
            bend_penalty=0.0,
            crossing_penalty=0.0,
            use_net_labels=self.use_net_labels,
            hide_bulk=self.hide_bulk,
        ).route(
            state,
            StageContext(
                seed=context.seed,
                cost_model=context.cost_model,
                rules=context.rules,
            ),
        )
        result = replace(routed, algorithm=self.name)
        context.emit(
            stage=DrawingStage.ROUTE,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class AStarRouter:
    """Obstacle-aware multi-source A* rectilinear tree router."""

    bend_penalty: float = 2.5
    crossing_penalty: float = 4.0
    use_net_labels: bool = True
    hide_bulk: bool = True
    local_label_nets: frozenset[str] = frozenset()
    force_wire_nets: frozenset[str] = frozenset()
    signal_priorities: tuple[tuple[str, int], ...] = ()
    horizontal_corridors: tuple[tuple[str, int], ...] = ()
    seed_paths: tuple[tuple[str, WirePath], ...] = ()
    explicit_wired_terminals: tuple[tuple[str, tuple[str, ...]], ...] = ()
    explicit_labelled_terminals: tuple[tuple[str, tuple[str, ...]], ...] = ()
    label_display_texts: tuple[tuple[str, str], ...] = ()
    protected_points: tuple[tuple[str, GridPoint], ...] = ()
    signal_order: str = "fanout"
    name: str = "astar"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Route rails first, then difficult signal nets with incremental A*."""

        if not state.placements:
            raise ValueError("AStarRouter requires a placed state")
        bounds = _routing_bounds(state, padding=4)
        blocked = {placement.center for placement in state.placements}
        edge_owner: dict[tuple[GridPoint, GridPoint], str] = {}
        point_owners: dict[GridPoint, set[str]] = defaultdict(set)
        terminal_owners: dict[GridPoint, set[str]] = defaultdict(set)
        for terminal_net in state.problem.nets:
            for _label, point in route_pin_points(state, terminal_net.name):
                terminal_owners[point].add(terminal_net.name)
        for protected_net, point in self.protected_points:
            terminal_owners[point].add(protected_net)
        completed: dict[str, NetRoute] = {}
        allow_bulk_only_well = context.rules.enables(
            DrawingRuleId.BULK_ONLY_WELL_HIDDEN
        )

        rail_nets = [
            net
            for net in state.problem.nets
            if net.role in {NetRole.POWER, NetRole.GROUND}
        ]
        for net in rail_nets:
            pins, hidden = _presentation_pins(
                state,
                net.name,
                hide_bulk=self.hide_bulk,
                allow_bulk_only_well=allow_bulk_only_well,
            )
            if (
                self.use_net_labels
                and context.rules.enables(DrawingRuleId.LOCAL_SUPPLY_SYMBOLS)
                and can_hide_bulk_net(
                    state.problem,
                    net.name,
                    allow_bulk_only_well=allow_bulk_only_well,
                )
            ):
                local_pins = tuple(
                    (terminal, point)
                    for terminal, point in pins
                    if not terminal.startswith("port:")
                )
                hidden_ports = tuple(
                    terminal
                    for terminal, _point in pins
                    if terminal.startswith("port:")
                )
                route = NetRoute(
                    net=net.name,
                    paths=(),
                    labels=tuple(
                        NetLabel(
                            point=point,
                            text=net.name,
                            side=(
                                PortSide.TOP
                                if net.role == NetRole.POWER
                                else PortSide.BOTTOM
                            ),
                        )
                        for _terminal, point in local_pins
                    ),
                    hidden_terminals=tuple(sorted((*hidden, *hidden_ports))),
                )
                completed[net.name] = route
                continue
            explicit_bulk = (
                tuple(
                    (terminal, point)
                    for terminal, point in pins
                    if terminal.endswith(".b")
                )
                if self.use_net_labels
                else ()
            )
            wired_pins = tuple(
                (terminal, point)
                for terminal, point in pins
                if not self.use_net_labels or not terminal.endswith(".b")
            )
            route = (
                _rail_route(state, net.name, wired_pins)
                if len(wired_pins) >= 2
                else NetRoute(net=net.name, paths=())
            )
            labels: tuple[NetLabel, ...] = ()
            if explicit_bulk:
                anchor = next(
                    (item for item in wired_pins if item[0].startswith("port:")),
                    wired_pins[0] if wired_pins else explicit_bulk[0],
                )
                label_pins = tuple(dict.fromkeys((anchor, *explicit_bulk)))
                labels = tuple(
                    NetLabel(
                        point=point,
                        text=net.name,
                        side=_label_side(state, terminal, point),
                    )
                    for terminal, point in label_pins
                )
            route = replace(
                route,
                labels=labels,
                hidden_terminals=hidden,
            )
            completed[net.name] = route
            _claim_route(route, edge_owner, point_owners)

        routing_rule_plans = (
            _long_gate_input_rule_plans(
                state,
                context.rules,
                selected_nets=self.local_label_nets,
            )
            if self.use_net_labels and self.local_label_nets
            else {}
        )
        routing_rule_plans.update(_inverter_center_tap_rule_plans(state, context.rules))
        routing_rule_plans.update(_dff_routing_rule_plans(state, context.rules))
        routing_rule_plans.update(_tg_mux_routing_rule_plans(state, context.rules))
        routing_rule_plans.update(_tg_mux_tree_routing_rule_plans(state, context.rules))
        for plan_net, plan in routing_rule_plans.items():
            for planned_label in plan.labelled_pins:
                terminal_owners[planned_label.point].add(plan_net)
        signals = [net for net in state.problem.nets if net.role == NetRole.SIGNAL]
        signal_priorities = dict(self.signal_priorities)
        horizontal_corridors = dict(self.horizontal_corridors)
        configured_seed_paths: dict[str, list[WirePath]] = defaultdict(list)
        for seed_net, seed_path in self.seed_paths:
            configured_seed_paths[seed_net].append(seed_path)
        explicit_wired_terminals = dict(self.explicit_wired_terminals)
        explicit_labelled_terminals = dict(self.explicit_labelled_terminals)
        label_display_texts = dict(self.label_display_texts)
        for label_net, terminal_keys in self.explicit_labelled_terminals:
            selected = set(terminal_keys)
            for terminal, point in route_pin_points(state, label_net):
                if terminal in selected:
                    terminal_owners[point].add(label_net)
        signals.sort(
            key=lambda net: (
                -signal_priorities.get(net.name, 0),
                _signal_order_key(state, net, self.signal_order),
            )
        )
        for iteration, net in enumerate(signals, start=1):
            pins, hidden = _presentation_pins(
                state,
                net.name,
                hide_bulk=self.hide_bulk,
                allow_bulk_only_well=allow_bulk_only_well,
            )
            rule_plan = routing_rule_plans.get(net.name)
            if (
                net.name in self.force_wire_nets
                and rule_plan is not None
                and rule_plan.labelled_pins
            ):
                rule_plan = None
            resolved_label_pins: tuple[_PlannedLabel, ...] = ()
            seed_paths = tuple(configured_seed_paths.get(net.name, ()))
            anchor_seed_count = len(seed_paths)
            must_connect_seeds = (True,) * len(seed_paths)
            explicit_wires = explicit_wired_terminals.get(net.name)
            explicit_labels = explicit_labelled_terminals.get(net.name)
            if explicit_wires is not None or explicit_labels is not None:
                all_pins = pins
                wired_keys = set(explicit_wires or ())
                labelled_keys = set(explicit_labels or ())
                pins = tuple(item for item in all_pins if item[0] in wired_keys)
                resolved_label_pins = tuple(
                    _PlannedLabel(
                        terminal=terminal,
                        point=point,
                        display_text=label_display_texts.get(net.name),
                    )
                    for terminal, point in all_pins
                    if terminal in labelled_keys
                )
                if resolved_label_pins and pins:
                    source_terminal, source_point = min(
                        pins,
                        key=lambda item: (
                            not item[0].endswith((".d", ".s")),
                            item[0],
                        ),
                    )
                    resolved_label_pins = (
                        _PlannedLabel(
                            terminal=source_terminal,
                            point=source_point,
                            display_text=label_display_texts.get(net.name),
                        ),
                        *resolved_label_pins,
                    )
                rule_plan = None
            elif rule_plan is not None:
                if rule_plan.wired_terminals is not None:
                    pins = tuple(
                        item for item in pins if item[0] in rule_plan.wired_terminals
                    )
                resolved_label_pins = rule_plan.labelled_pins
                seed_paths = (*seed_paths, *rule_plan.seed_paths)
                must_connect_seeds = (
                    *must_connect_seeds,
                    *((not rule_plan.labelled_pins,) * len(rule_plan.seed_paths)),
                )
            elif (
                self.use_net_labels
                and net.name not in self.force_wire_nets
                and _prefer_net_labels(state, net.name, pins)
            ):
                label_pins = tuple(
                    (terminal, point)
                    for terminal, point in pins
                    if not terminal.startswith("port:")
                )
                hidden_ports = tuple(
                    terminal
                    for terminal, _point in pins
                    if terminal.startswith("port:")
                )
                completed[net.name] = NetRoute(
                    net=net.name,
                    paths=(),
                    labels=tuple(
                        NetLabel(
                            point=point,
                            text=net.name,
                            side=_label_side(state, terminal, point),
                        )
                        for terminal, point in label_pins
                    ),
                    hidden_terminals=tuple(sorted((*hidden, *hidden_ports))),
                )
                _emit_routing_progress(
                    state,
                    completed,
                    iteration=iteration,
                    algorithm=self.name,
                    context=context,
                )
                continue
            elif self.use_net_labels and net.name not in self.force_wire_nets:
                hybrid = _hybrid_gate_label_pins(state, net.name, pins)
                if hybrid is not None:
                    pins, hybrid_label_pins = hybrid
                    resolved_label_pins = tuple(
                        _PlannedLabel(terminal=terminal, point=point)
                        for terminal, point in hybrid_label_pins
                    )
            if len(pins) < 2 and not seed_paths:
                completed[net.name] = NetRoute(
                    net=net.name,
                    paths=(),
                    labels=tuple(
                        NetLabel(
                            point=label.point,
                            text=net.name,
                            side=label.side
                            or _label_side(state, label.terminal, label.point),
                            display_text=label.display_text,
                        )
                        for label in resolved_label_pins
                    ),
                    hidden_terminals=hidden,
                )
                _emit_routing_progress(
                    state,
                    completed,
                    iteration=iteration,
                    algorithm=self.name,
                    context=context,
                )
                continue
            paths: list[WirePath] = []
            tree: set[GridPoint] = set()
            seed_point_groups: list[set[GridPoint]] = []
            for seed_path in seed_paths:
                seed_points = {
                    point for edge in expand_path(seed_path) for point in edge
                }
                if not seed_points:
                    seed_points.update(seed_path.points)
                seed_point_groups.append(seed_points)
                paths.append(seed_path)
                tree.update(seed_points)
                _claim_path(seed_path, net.name, edge_owner, point_owners)

            # Add every seed before testing connectivity.  Several independent
            # looking rule fragments can form one intended bus only after a
            # later fragment is present; connecting eagerly makes asymmetric
            # doglegs.  Labelled rule groups remain virtual islands, while
            # configured feedback and unlabelled rule groups must form one
            # physical component.
            required_points = {
                point
                for required, points in zip(
                    must_connect_seeds,
                    seed_point_groups,
                    strict=True,
                )
                if required
                for point in points
            }
            seed_graph: nx.Graph[GridPoint] = nx.Graph()
            for path in paths:
                seed_graph.add_edges_from(expand_path(path))
            required_components = sorted(
                (
                    set(component)
                    for component in nx.connected_components(seed_graph)
                    if set(component) & required_points
                ),
                key=lambda component: min(component),
            )
            if required_components:
                connected = required_components[0]
                for component in required_components[1:]:
                    if component & connected:
                        connected.update(component)
                        continue
                    seed_start, _goal = min(
                        ((start, goal) for start in component for goal in connected),
                        key=lambda pair: (
                            pair[0].manhattan_distance(pair[1]),
                            pair,
                        ),
                    )
                    connector_points: tuple[GridPoint, ...] | None = None
                    for expansion in (0, 6, 12):
                        connector_points = _astar_path(
                            start=seed_start,
                            goals=connected,
                            bounds=_expand_bounds(bounds, expansion),
                            blocked=blocked,
                            net=net.name,
                            edge_owner=edge_owner,
                            point_owners=point_owners,
                            terminal_owners=terminal_owners,
                            bend_penalty=self.bend_penalty,
                            crossing_penalty=self.crossing_penalty,
                            crossing_policy=context.rules.crossing_policy,
                            preferred_corridor_y=horizontal_corridors.get(net.name),
                        )
                        if connector_points is not None:
                            break
                    if connector_points is None:
                        continue
                    connector = WirePath(connector_points)
                    paths.append(connector)
                    tree.update(connector_points)
                    connected.update((*component, *connector_points))
                    _claim_path(connector, net.name, edge_owner, point_owners)

            terminal_points = {point for _terminal, point in pins}
            for seed_path in seed_paths[:anchor_seed_count]:
                for seed_endpoint in (
                    seed_path.points[0],
                    seed_path.points[-1],
                ):
                    if seed_endpoint in terminal_points:
                        continue
                    _anchor_label, anchor_point = min(
                        pins,
                        key=lambda item: (
                            item[1].manhattan_distance(seed_endpoint),
                            abs(item[1].x - seed_endpoint.x),
                            item[0],
                        ),
                    )
                    anchor_points: tuple[GridPoint, ...] | None = None
                    for expansion in (0, 6, 12):
                        anchor_points = _astar_path(
                            start=anchor_point,
                            goals={seed_endpoint},
                            bounds=_expand_bounds(bounds, expansion),
                            blocked=blocked,
                            net=net.name,
                            edge_owner=edge_owner,
                            point_owners=point_owners,
                            terminal_owners=terminal_owners,
                            bend_penalty=self.bend_penalty,
                            crossing_penalty=self.crossing_penalty,
                            crossing_policy=context.rules.crossing_policy,
                            preferred_corridor_y=horizontal_corridors.get(net.name),
                        )
                        if anchor_points is not None:
                            break
                    if anchor_points is None:
                        continue
                    anchor_path = WirePath(anchor_points)
                    paths.append(anchor_path)
                    tree.update(anchor_points)
                    _claim_path(anchor_path, net.name, edge_owner, point_owners)
            if not tree:
                tree = {pins[0][1]}
            remaining = [item for item in pins if item[1] not in tree]
            unrouted: list[str] = []
            while remaining:
                label, target = min(
                    remaining,
                    key=lambda item: (
                        min(item[1].manhattan_distance(point) for point in tree),
                        item[0],
                    ),
                )
                remaining.remove((label, target))
                if target in tree:
                    continue
                path_points: tuple[GridPoint, ...] | None = None
                for expansion in (0, 6, 12):
                    path_points = _astar_path(
                        start=target,
                        goals=tree,
                        bounds=_expand_bounds(bounds, expansion),
                        blocked=blocked,
                        net=net.name,
                        edge_owner=edge_owner,
                        point_owners=point_owners,
                        terminal_owners=terminal_owners,
                        bend_penalty=self.bend_penalty,
                        crossing_penalty=self.crossing_penalty,
                        crossing_policy=context.rules.crossing_policy,
                        preferred_corridor_y=horizontal_corridors.get(net.name),
                    )
                    if path_points is not None:
                        break
                if path_points is None:
                    unrouted.append(label)
                    continue
                path = WirePath(points=path_points)
                paths.append(path)
                tree.update(path_points)
                _claim_path(path, net.name, edge_owner, point_owners)

            route = NetRoute(
                net=net.name,
                paths=tuple(paths),
                junctions=_route_junctions(tuple(paths)),
                unrouted_terminals=tuple(sorted(unrouted)),
                labels=tuple(
                    NetLabel(
                        point=label.point,
                        text=net.name,
                        side=label.side
                        or _label_side(state, label.terminal, label.point),
                        display_text=label.display_text,
                    )
                    for label in resolved_label_pins
                ),
                hidden_terminals=hidden,
            )
            completed[net.name] = route
            _emit_routing_progress(
                state,
                completed,
                algorithm=self.name,
                iteration=iteration,
                context=context,
            )

        routes = tuple(completed[net.name] for net in state.problem.nets)
        return replace(
            state,
            stage=DrawingStage.ROUTE,
            algorithm=self.name,
            routes=routes,
        )


@dataclass(frozen=True, slots=True)
class NegotiatedRouter:
    """Try deterministic net orders and retain the best legal route forest."""

    orders: tuple[str, ...] = ("fanout", "local-first", "ports-first")
    use_net_labels: bool = True
    hide_bulk: bool = True
    try_long_gate_input_labels: bool = True
    name: str = "negotiated"

    def route(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Route several orderings, selecting legality before soft cost."""

        candidates: list[tuple[SchematicState, CostReport]] = []
        failures: list[str] = []
        long_gate_inputs = (
            _long_gate_input_nets(state, context.rules)
            if self.use_net_labels and self.try_long_gate_input_labels
            else ()
        )
        label_modes: list[frozenset[str]] = [frozenset()]
        label_modes.extend(frozenset((net,)) for net in long_gate_inputs)
        if len(long_gate_inputs) > 1:
            label_modes.append(frozenset(long_gate_inputs))
        for order in self.orders:
            for local_label_nets in label_modes:
                label_suffix = (
                    "+".join(sorted(local_label_nets)) if local_label_nets else "wires"
                )
                variant = f"{order}:{label_suffix}"
                try:
                    candidate = AStarRouter(
                        signal_order=order,
                        use_net_labels=self.use_net_labels,
                        hide_bulk=self.hide_bulk,
                        local_label_nets=local_label_nets,
                    ).route(state, context)
                except (KeyError, ValueError) as error:
                    failures.append(f"{variant}: {error}")
                    continue
                candidate = candidate.with_annotation("routing_variant", variant)
                report = score_routing(candidate, context.cost_model, context.rules)
                candidates.append((candidate, report))
        if not candidates:
            raise ValueError(
                "negotiated router produced no candidate"
                + (f" ({'; '.join(failures)})" if failures else "")
            )
        selected, _report = min(
            candidates,
            key=lambda item: item[1].selection_key,
        )
        result = replace(selected, algorithm=self.name)
        context.emit(
            stage=DrawingStage.ROUTE,
            algorithm=self.name,
            iteration=len(candidates),
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class NoOpTidier:
    """Reference tidy plugin that leaves geometry unchanged."""

    name: str = "noop"

    def tidy(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Advance the stage without changing any geometry."""

        result = replace(state, stage=DrawingStage.TIDY, algorithm=self.name)
        context.emit(
            stage=DrawingStage.TIDY,
            algorithm=self.name,
            iteration=0,
            state=result,
        )
        return result


@dataclass(frozen=True, slots=True)
class OrthogonalTidier:
    """Topology-preserving path simplification and duplicate removal."""

    name: str = "orthogonal"

    def tidy(self, state: SchematicState, context: StageContext) -> SchematicState:
        """Remove cycles, repeated points, and collinear doglegs transactionally."""

        routes: list[NetRoute] = []
        for route in state.routes:
            paths = _canonical_tree_paths(route.paths)
            routes.append(
                NetRoute(
                    net=route.net,
                    paths=paths,
                    junctions=_route_junctions(paths),
                    unrouted_terminals=route.unrouted_terminals,
                    labels=route.labels,
                    hidden_terminals=route.hidden_terminals,
                )
            )
        proposal = replace(
            state,
            stage=DrawingStage.TIDY,
            algorithm=self.name,
            routes=tuple(routes),
        )
        tidy_iterations = 0
        if context.rules.enables(DrawingRuleId.TEXT_GRAPHICS_CLEARANCE):
            proposal, tidy_iterations = _resolve_text_collisions(
                proposal,
                context=context,
            )
        before = score_tidy(state, context.cost_model, context.rules)
        after = score_tidy(proposal, context.cost_model, context.rules)
        if not set(after.hard_violations).issubset(before.hard_violations):
            proposal = replace(state, stage=DrawingStage.TIDY, algorithm=self.name)
        context.emit(
            stage=DrawingStage.TIDY,
            algorithm=self.name,
            iteration=tidy_iterations,
            state=proposal,
        )
        return proposal


def _resolve_text_collisions(
    state: SchematicState,
    *,
    context: StageContext,
) -> tuple[SchematicState, int]:
    """Choose label directions that strictly improve presentation clearance."""

    working = state
    report = presentation_conflicts(working)
    iteration = 0
    if report.total == 0:
        return working, iteration
    side_order = (
        PortSide.LEFT,
        PortSide.RIGHT,
        PortSide.TOP,
        PortSide.BOTTOM,
    )
    for _pass_index in range(4):
        changed = False
        for route_index, route in enumerate(working.routes):
            try:
                role = working.problem.net(route.net).role
            except KeyError:
                role = NetRole.SIGNAL
            if role != NetRole.SIGNAL:
                continue
            for label_index, label in enumerate(route.labels):
                best_state = working
                best_report = report
                for side in (
                    label.side,
                    *(item for item in side_order if item != label.side),
                ):
                    if side == label.side:
                        continue
                    candidate = _replace_label_side(
                        working,
                        route_index=route_index,
                        label_index=label_index,
                        side=side,
                    )
                    candidate_report = presentation_conflicts(candidate)
                    if candidate_report.selection_key < best_report.selection_key:
                        best_state = candidate
                        best_report = candidate_report
                if best_state is working:
                    continue
                working = best_state
                report = best_report
                changed = True
                iteration += 1
                context.emit(
                    stage=DrawingStage.TIDY,
                    algorithm=working.algorithm,
                    iteration=iteration,
                    state=working,
                )
                if report.total == 0:
                    return working, iteration
        if not changed:
            break
    return working, iteration


def _replace_label_side(
    state: SchematicState,
    *,
    route_index: int,
    label_index: int,
    side: PortSide,
) -> SchematicState:
    """Return one state with only one net-label presentation side changed."""

    routes = list(state.routes)
    route = routes[route_index]
    labels = list(route.labels)
    labels[label_index] = replace(labels[label_index], side=side)
    routes[route_index] = replace(route, labels=tuple(labels))
    return replace(state, routes=tuple(routes))


def _primitive_order_key(
    state: SchematicState, primitive: Primitive
) -> tuple[int, int, str]:
    if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}:
        gate = primitive.net_for("g")
        gate_key = _gate_order_key(state, gate)
        return (gate_key[0], gate_key[1], primitive.name)
    return (len(state.problem.ports) + len(state.problem.nets), 0, primitive.name)


def _gate_order_key(state: SchematicState, gate: str) -> tuple[int, int, str]:
    try:
        port_index = state.problem.ports.index(gate)
    except ValueError:
        port_index = len(state.problem.ports) + next(
            (index for index, net in enumerate(state.problem.nets) if net.name == gate),
            len(state.problem.nets),
        )
        return (1, port_index, gate)
    return (0, port_index, gate)


def _preferred_orientation(state: SchematicState, primitive: Primitive) -> Orientation:
    if primitive.kind == DeviceKind.PMOS:
        source_role = state.problem.net(primitive.net_for("s")).role
        drain_role = state.problem.net(primitive.net_for("d")).role
        if source_role == NetRole.POWER:
            return Orientation.FLIP_VERTICAL
        if drain_role == NetRole.POWER:
            return Orientation.NORMAL
        return Orientation.FLIP_VERTICAL
    if primitive.kind == DeviceKind.NMOS:
        source_role = state.problem.net(primitive.net_for("s")).role
        drain_role = state.problem.net(primitive.net_for("d")).role
        if source_role == NetRole.GROUND:
            return Orientation.NORMAL
        if drain_role == NetRole.GROUND:
            return Orientation.FLIP_VERTICAL
    return Orientation.NORMAL


def _place_ports(
    state: SchematicState,
    *,
    right_x: int,
    bottom_y: int | None = None,
    placements: tuple[DevicePlacement, ...] = (),
) -> tuple[PortPlacement, ...]:
    left: list[str] = []
    right: list[str] = []
    power: list[str] = []
    ground: list[str] = []
    for port_name in state.problem.ports:
        side = infer_port_side(state.problem, port_name)
        if side == PortSide.TOP:
            power.append(port_name)
        elif side == PortSide.BOTTOM:
            ground.append(port_name)
        elif side == PortSide.LEFT:
            left.append(port_name)
        else:
            right.append(port_name)

    resolved_bottom_y = max(
        bottom_y or 0,
        14,
        5 + 2 * max(len(left), len(right), 1),
    )
    device_placements = placements
    placement_by_device = {item.device: item for item in device_placements}
    min_center_x = min(
        (item.center.x for item in device_placements),
        default=3,
    )
    min_center_y = min(
        (item.center.y for item in device_placements),
        default=4,
    )
    data_axis_y = round(
        (
            min((item.center.y for item in device_placements), default=4)
            + max((item.center.y for item in device_placements), default=10)
        )
        / 2
    )
    port_placements: list[PortPlacement] = []
    occupied_left_y: set[int] = set()
    for index, net_name in enumerate(left):
        diffusion_y = _diffusion_anchor_y(
            state,
            net_name,
            placement_by_device,
        )
        gate_y = _leftmost_gate_anchor_y(
            state,
            net_name,
            placement_by_device,
        )
        preferred_y = (
            diffusion_y
            if diffusion_y is not None
            else gate_y
            if gate_y is not None
            else data_axis_y
            if len(left) == 1
            else 4 + 2 * index
        )
        port_y = _nearest_free_track(preferred_y, occupied_left_y, spacing=2)
        occupied_left_y.add(port_y)
        port_placements.append(
            PortPlacement(
                net=net_name,
                point=GridPoint(min_center_x - 3, port_y),
                side=PortSide.LEFT,
            )
        )
    right_start = max(4, 7 - len(right))
    occupied_right_y: set[int] = set()
    for index, net_name in enumerate(right):
        diffusion_y = _diffusion_anchor_y(
            state,
            net_name,
            placement_by_device,
        )
        preferred_y = (
            diffusion_y if diffusion_y is not None else right_start + 2 * index
        )
        port_y = _nearest_free_track(preferred_y, occupied_right_y, spacing=2)
        occupied_right_y.add(port_y)
        port_placements.append(
            PortPlacement(
                net=net_name,
                point=GridPoint(right_x, port_y),
                side=PortSide.RIGHT,
            )
        )
    for index, net_name in enumerate(power):
        rail_x = _supply_port_x(state, net_name, placement_by_device, fallback=index)
        port_placements.append(
            PortPlacement(
                net=net_name,
                point=GridPoint(rail_x, min_center_y - 3 - 2 * index),
                side=PortSide.TOP,
            )
        )
    for index, net_name in enumerate(ground):
        rail_x = _supply_port_x(state, net_name, placement_by_device, fallback=index)
        port_placements.append(
            PortPlacement(
                net=net_name,
                point=GridPoint(rail_x, resolved_bottom_y + 2 * index),
                side=PortSide.BOTTOM,
            )
        )
    order = {name: index for index, name in enumerate(state.problem.ports)}
    port_placements.sort(key=lambda item: order[item.net])
    return tuple(port_placements)


def _diffusion_anchor_y(
    state: SchematicState,
    net: str,
    placements: dict[str, DevicePlacement],
) -> int | None:
    """Return the rounded centerline of a net's placed diffusion anchors."""

    anchors = [
        terminal_point(primitive, placements[primitive.name], pin.terminal).y
        for primitive in state.problem.primitives
        if primitive.name in placements
        for pin in primitive.pins
        if pin.net == net and pin.terminal in {"d", "s", "a", "c"}
    ]
    if not anchors:
        return None
    return round(sum(anchors) / len(anchors))


def _leftmost_gate_anchor_y(
    state: SchematicState,
    net: str,
    placements: dict[str, DevicePlacement],
) -> int | None:
    """Return the gate y coordinate nearest the left input boundary."""

    anchors = [
        terminal_point(primitive, placements[primitive.name], pin.terminal)
        for primitive in state.problem.primitives
        if primitive.name in placements
        for pin in primitive.pins
        if pin.net == net and pin.terminal == "g"
    ]
    if not anchors:
        return None
    min_x = min(point.x for point in anchors)
    leftmost = [point.y for point in anchors if point.x == min_x]
    return round(sum(leftmost) / len(leftmost))


def _apply_structural_port_rules(
    state: SchematicState,
    placements: tuple[DevicePlacement, ...],
    ports: tuple[PortPlacement, ...],
    rules: DrawingRuleSet,
) -> tuple[PortPlacement, ...]:
    """Place semantic data/control ports beside their owning circuit blocks."""

    placed = replace(state, placements=placements, ports=ports)
    if rules.enables(DrawingRuleId.MASTER_SLAVE_LATCH_TOPOLOGY):
        dff = _master_slave_dff_motif(placed)
        if dff is not None:
            data_net = next(
                net for net in dff.input_gate.endpoints if net != dff.master.state
            )
            data_anchor = _pin_center(
                _tg_endpoint_pins(placed, dff.input_gate, data_net),
                rules.geometry.data_axis,
            )
            data_y = (
                rules.geometry.data_axis - 1
                if rules.enables(DrawingRuleId.SEPARATE_DATA_FEEDBACK_LANES)
                else data_anchor.y
            )
            clock_net = dff.clock_inverter.inputs[0]
            clock_anchor = _pin_center(
                _motif_gate_pins(placed, dff.clock_inverter),
                rules.geometry.data_axis,
            )
            output_net = dff.slave.state
            output_device_anchor = _pin_center(
                _motif_output_pins(placed, dff.slave.feedback),
                rules.geometry.data_axis,
            )
            replacements = {
                data_net: replace(
                    placed.port(data_net),
                    point=GridPoint(data_anchor.x - 2, data_y),
                    side=PortSide.LEFT,
                ),
                clock_net: replace(
                    placed.port(clock_net),
                    point=GridPoint(clock_anchor.x - 2, clock_anchor.y),
                    side=PortSide.LEFT,
                ),
                output_net: replace(
                    placed.port(output_net),
                    point=GridPoint(output_device_anchor.x + 2, data_y),
                    side=PortSide.RIGHT,
                ),
            }
            return tuple(replacements.get(port.net, port) for port in ports)

    if not rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY):
        return ports
    bank = _tg_mux_bank_motif(placed)
    if bank is None:
        return ports
    mux_replacements: dict[str, PortPlacement] = {}
    for lane in bank.lanes:
        select_anchor = _pin_center(
            _motif_gate_pins(placed, lane.select_inverter),
            rules.geometry.data_axis,
        )
        output_anchor = _pin_center(
            _motif_output_pins(placed, lane.output_inverter),
            rules.geometry.data_axis,
        )
        mux_replacements[lane.select] = replace(
            placed.port(lane.select),
            point=GridPoint(select_anchor.x - 1, select_anchor.y),
            side=PortSide.LEFT,
        )
        mux_replacements[lane.output] = replace(
            placed.port(lane.output),
            point=GridPoint(output_anchor.x + 3, output_anchor.y),
            side=PortSide.RIGHT,
        )
    return tuple(mux_replacements.get(port.net, port) for port in ports)


def _supply_port_x(
    state: SchematicState,
    net: str,
    placements: dict[str, DevicePlacement],
    *,
    fallback: int,
) -> int:
    """Place a supply symbol near the median device anchor it serves."""

    non_bulk = sorted(
        terminal_point(primitive, placements[primitive.name], pin.terminal).x
        for primitive in state.problem.primitives
        if primitive.name in placements
        for pin in primitive.pins
        if pin.net == net and pin.terminal != "b"
    )
    anchors = non_bulk or sorted(
        terminal_point(primitive, placements[primitive.name], pin.terminal).x
        for primitive in state.problem.primitives
        if primitive.name in placements
        for pin in primitive.pins
        if pin.net == net
    )
    return anchors[len(anchors) // 2] if anchors else fallback


def _nearest_free_track(preferred: int, occupied: set[int], *, spacing: int) -> int:
    """Return the closest deterministic coordinate respecting port spacing."""

    if spacing <= 0:
        raise ValueError("spacing must be positive")
    for distance in range(0, 10_000, spacing):
        candidates = (
            (preferred,)
            if distance == 0
            else (preferred + distance, preferred - distance)
        )
        for candidate in candidates:
            if all(abs(candidate - used) >= spacing for used in occupied):
                return candidate
    raise RuntimeError("could not legalize port track")


type _NetworkOrder = tuple[tuple[Primitive, str], ...]


@dataclass(frozen=True, slots=True)
class _StaticPlacementMotif:
    """One complementary static-CMOS gate inside a compound cell."""

    output: str
    inputs: tuple[str, ...]
    p_order: _NetworkOrder
    n_order: _NetworkOrder

    @property
    def devices(self) -> frozenset[str]:
        """Return primitive names owned by this motif."""

        return frozenset(
            primitive.name for primitive, _top_net in (*self.p_order, *self.n_order)
        )


@dataclass(frozen=True, slots=True)
class _TransmissionGatePlacementMotif:
    """One complementary pass-gate pair inside a compound cell."""

    pmos: Primitive
    nmos: Primitive
    endpoints: tuple[str, str]

    @property
    def devices(self) -> frozenset[str]:
        """Return primitive names owned by this motif."""

        return frozenset((self.pmos.name, self.nmos.name))


@dataclass(frozen=True, slots=True)
class _LatchPlacementMotif:
    """Two reciprocal inverters with one externally addressable state net."""

    state: str
    complement: str
    forward: _StaticPlacementMotif
    feedback: _StaticPlacementMotif


@dataclass(frozen=True, slots=True)
class _MasterSlaveDffPlacementMotif:
    """Structurally recognized two-latch, two-TG master/slave register."""

    clock_inverter: _StaticPlacementMotif
    input_gate: _TransmissionGatePlacementMotif
    master: _LatchPlacementMotif
    transfer_gate: _TransmissionGatePlacementMotif
    slave: _LatchPlacementMotif


@dataclass(frozen=True, slots=True)
class _TgMuxLanePlacementMotif:
    """One inverter-controlled 2:1 transmission-gate mux and output stage."""

    select: str
    select_bar: str
    data_when_low: str
    data_when_high: str
    mux_output: str
    output: str
    select_inverter: _StaticPlacementMotif
    low_gate: _TransmissionGatePlacementMotif
    high_gate: _TransmissionGatePlacementMotif
    output_inverter: _StaticPlacementMotif

    @property
    def data_nets(self) -> frozenset[str]:
        """Return the two unordered mux data sources."""

        return frozenset((self.data_when_low, self.data_when_high))

    @property
    def data_key(self) -> tuple[str, str]:
        """Return the data sources in select-low/select-high order."""

        return (self.data_when_low, self.data_when_high)

    @property
    def devices(self) -> frozenset[str]:
        """Return primitive names owned by this complete mux lane."""

        return (
            self.select_inverter.devices
            | self.low_gate.devices
            | self.high_gate.devices
            | self.output_inverter.devices
        )


@dataclass(frozen=True, slots=True)
class _TgMuxBankPlacementMotif:
    """Parallel mux lanes sharing the same two conditioned data sources."""

    data_sources: tuple[_StaticPlacementMotif, ...]
    lanes: tuple[_TgMuxLanePlacementMotif, ...]

    @property
    def data_nets(self) -> frozenset[str]:
        """Return the data-source nets shared by every lane."""

        return self.lanes[0].data_nets

    @property
    def devices(self) -> frozenset[str]:
        """Return every primitive owned by the bank."""

        return frozenset(
            device for motif in self.data_sources for device in motif.devices
        ) | frozenset(device for lane in self.lanes for device in lane.devices)


@dataclass(frozen=True, slots=True)
class _TgMuxTreePlacementMotif:
    """A multi-level pass-gate mux tree with conditioned data leaves."""

    root_net: str
    output_inverter: _StaticPlacementMotif
    data_sources: tuple[_StaticPlacementMotif, ...]
    control_inverters: tuple[_StaticPlacementMotif, ...]
    pass_gates: tuple[_TransmissionGatePlacementMotif, ...]
    distances: tuple[tuple[str, int], ...]

    @property
    def devices(self) -> frozenset[str]:
        """Return every primitive owned by the complete tree."""

        return (
            self.output_inverter.devices
            | frozenset(
                device
                for motif in (*self.data_sources, *self.control_inverters)
                for device in motif.devices
            )
            | frozenset(device for gate in self.pass_gates for device in gate.devices)
        )


@dataclass(frozen=True, slots=True)
class _PlannedLabel:
    """A local label anchor with an optional semantic outward direction."""

    terminal: str
    point: GridPoint
    side: PortSide | None = None
    display_text: str | None = None


@dataclass(frozen=True, slots=True)
class _NetRoutingRulePlan:
    """Resolved physical/label presentation and seed geometry for one net."""

    wired_terminals: frozenset[str] | None = None
    labelled_pins: tuple[_PlannedLabel, ...] = ()
    seed_paths: tuple[WirePath, ...] = ()


type _PlacementMotif = _StaticPlacementMotif | _TransmissionGatePlacementMotif


def _semantic_dff_partitions(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[Partition, ...] | None:
    """Partition a recognized DFF into clock, TG, master, and slave blocks."""

    if not rules.enables(DrawingRuleId.MASTER_SLAVE_LATCH_TOPOLOGY):
        return None
    motif = _master_slave_dff_motif(state)
    if motif is None:
        return None
    groups = (
        ("clock_phase", motif.clock_inverter.devices),
        ("input_tg", motif.input_gate.devices),
        (
            "master_latch",
            motif.master.forward.devices | motif.master.feedback.devices,
        ),
        ("transfer_tg", motif.transfer_gate.devices),
        (
            "slave_latch",
            motif.slave.forward.devices | motif.slave.feedback.devices,
        ),
    )
    return tuple(
        Partition(name=name, members=tuple(sorted(members))) for name, members in groups
    )


def _semantic_tg_mux_partitions(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[Partition, ...] | None:
    """Keep shared data logic and each complete mux lane atomic."""

    if not rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY):
        return None
    bank = _tg_mux_bank_motif(state)
    if bank is None:
        return None
    groups: list[tuple[str, frozenset[str]]] = [
        (
            "shared_data_logic",
            frozenset(
                device for source in bank.data_sources for device in source.devices
            ),
        )
    ]
    groups.extend(
        (f"mux_lane_{index}", lane.devices) for index, lane in enumerate(bank.lanes)
    )
    return tuple(
        Partition(name=name, members=tuple(sorted(members)))
        for name, members in groups
        if members
    )


def _compound_motif_placements(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...] | None:
    """Place a cell fully decomposable into static gates and pass gates."""

    if any(
        primitive.kind not in {DeviceKind.PMOS, DeviceKind.NMOS}
        for primitive in state.problem.primitives
    ):
        return None

    transmission_gates = _find_transmission_gate_placement_motifs(state)
    motifs: list[_PlacementMotif] = list(transmission_gates)
    used: set[str] = {
        device for motif in transmission_gates for device in motif.devices
    }
    static_candidates = sorted(
        _find_static_placement_motifs(state, excluded=frozenset(used)),
        key=lambda motif: (-len(motif.devices), motif.output),
    )
    for static_motif in static_candidates:
        if static_motif.devices.isdisjoint(used):
            motifs.append(static_motif)
            used.update(static_motif.devices)

    expected = {primitive.name for primitive in state.problem.primitives}
    if len(motifs) < 2 or used != expected:
        return None

    static_motifs = tuple(
        motif for motif in motifs if isinstance(motif, _StaticPlacementMotif)
    )
    dff = _find_master_slave_dff_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )
    if dff is not None:
        return _place_master_slave_dff(dff, rules)

    mux_tree = _find_tg_mux_tree_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )
    if mux_tree is not None and rules.enables(
        DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY
    ):
        return _place_tg_mux_tree(mux_tree, state, rules)

    mux_bank = _find_tg_mux_bank_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )
    if mux_bank is not None and rules.enables(DrawingRuleId.SYMMETRIC_TG_MUX_LANES):
        mux_placements = _place_tg_mux_bank(mux_bank, rules)
        if mux_placements is not None:
            return mux_placements

    return _place_layered_compound_motifs(state, tuple(motifs), rules)


def _place_layered_compound_motifs(
    state: SchematicState,
    motifs: tuple[_PlacementMotif, ...],
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...]:
    """Place a generic motif graph by logic layer and barycentric lane order."""

    geometry = rules.geometry
    net_depths = _compound_net_depths(state, motifs)
    structure = analyze_structure(state)
    structure_depths = structure.block_depths
    device_to_block = structure.device_to_block
    motif_by_id = {min(motif.devices): motif for motif in motifs}
    layers: dict[int, list[str]] = defaultdict(list)
    for motif_id, motif in motif_by_id.items():
        depth = _motif_depth(motif, net_depths)
        if depth >= 10_000:
            fallback_depths = [
                structure_depths[device_to_block[device]]
                for device in motif.devices
                if device in device_to_block
                and device_to_block[device] in structure_depths
            ]
            depth = max(fallback_depths, default=0) + 1
        layers[depth].append(motif_id)

    # Remove unused numeric gaps: only relative logic order matters for x.
    compact_layers = {
        index: sorted(
            layers[depth],
            key=lambda motif_id: (
                _motif_port_rank(state, motif_by_id[motif_id]),
                motif_id,
            ),
        )
        for index, depth in enumerate(sorted(layers))
    }
    adjacency = _motif_adjacency(state, motif_by_id)
    ordered_layers = _barycentric_layer_order(compact_layers, adjacency)

    layer_x: dict[int, int] = {}
    layer_metrics: dict[int, tuple[int, int, int]] = {}
    x_cursor = 5
    for layer in sorted(ordered_layers):
        layer_x[layer] = x_cursor
        motif_width = max(
            (
                _motif_width(motif_by_id[motif_id], geometry)
                for motif_id in ordered_layers[layer]
            ),
            default=geometry.motif_pitch,
        )
        motif_count = len(ordered_layers[layer])
        column_count = max(1, math.ceil(motif_count / 4))
        rows_per_column = max(1, math.ceil(motif_count / column_count))
        layer_metrics[layer] = (motif_width, column_count, rows_per_column)
        width = motif_width * column_count + 3 * (column_count - 1)
        x_cursor += width + 4

    raw_by_layer: dict[int, list[DevicePlacement]] = defaultdict(list)
    spans: dict[int, tuple[int, int]] = {}
    row_delta = geometry.n_row - geometry.p_row
    data_delta = geometry.data_axis - geometry.p_row
    for layer in sorted(ordered_layers):
        motif_width, column_count, rows_per_column = layer_metrics[layer]
        p_rows = [geometry.p_row] * column_count
        for index, motif_id in enumerate(ordered_layers[layer]):
            column = min(column_count - 1, index // rows_per_column)
            p_row = p_rows[column]
            motif = motif_by_id[motif_id]
            lane_geometry = replace(
                geometry,
                p_row=p_row,
                data_axis=p_row + data_delta,
                n_row=p_row + row_delta,
            )
            if isinstance(motif, _StaticPlacementMotif):
                motif_placements, _width = _place_static_motif(
                    motif,
                    x_cursor=layer_x[layer] + column * (motif_width + 3),
                    geometry=lane_geometry,
                )
            else:
                motif_placements, _width = _place_transmission_gate_motif(
                    motif,
                    x_cursor=layer_x[layer] + column * (motif_width + 3),
                    net_depths=net_depths,
                    rules=rules,
                    geometry=lane_geometry,
                )
            raw_by_layer[layer].extend(motif_placements)
            p_rows[column] = max(item.center.y for item in motif_placements) + 3
        layer_points = raw_by_layer[layer]
        spans[layer] = (
            min(item.center.y for item in layer_points),
            max(item.center.y for item in layer_points),
        )

    max_span = max((high - low for low, high in spans.values()), default=0)
    placements: list[DevicePlacement] = []
    for layer in sorted(raw_by_layer):
        low, high = spans[layer]
        target_low = geometry.p_row + (max_span - (high - low)) // 2
        placements.extend(
            _translate_placements(raw_by_layer[layer], dy=target_low - low)
        )
    return tuple(sorted(placements, key=lambda placement: placement.device))


def _motif_width(motif: _PlacementMotif, geometry: GeometryProfile) -> int:
    """Return conservative horizontal space for one motif template."""

    if isinstance(motif, _TransmissionGatePlacementMotif):
        return geometry.motif_pitch
    columns = max(len(motif.p_order), len(motif.n_order), 1)
    return geometry.parallel_pitch * (columns - 1) + geometry.motif_pitch


def _motif_nets(motif: _PlacementMotif) -> frozenset[str]:
    """Return signal nets that determine motif adjacency and lane order."""

    if isinstance(motif, _StaticPlacementMotif):
        return frozenset((*motif.inputs, motif.output))
    return frozenset(
        (
            *motif.endpoints,
            motif.pmos.net_for("g"),
            motif.nmos.net_for("g"),
        )
    )


def _motif_port_rank(state: SchematicState, motif: _PlacementMotif) -> int:
    """Prefer the source CDL port order for initial vertical lane order."""

    ranks = [
        state.problem.ports.index(net)
        for net in _motif_nets(motif)
        if net in state.problem.ports
    ]
    return min(ranks, default=len(state.problem.ports) + 1)


def _motif_adjacency(
    state: SchematicState,
    motif_by_id: dict[str, _PlacementMotif],
) -> dict[str, set[str]]:
    """Build undirected signal adjacency for crossing-minimizing sweeps."""

    adjacency: dict[str, set[str]] = {motif_id: set() for motif_id in motif_by_id}
    by_net: dict[str, list[str]] = defaultdict(list)
    for motif_id, motif in motif_by_id.items():
        for net in _motif_nets(motif):
            if state.problem.net(net).role == NetRole.SIGNAL:
                by_net[net].append(motif_id)
    for motif_ids in by_net.values():
        for left, right in itertools.combinations(sorted(set(motif_ids)), 2):
            adjacency[left].add(right)
            adjacency[right].add(left)
    return adjacency


def _barycentric_layer_order(
    layers: dict[int, list[str]],
    adjacency: dict[str, set[str]],
) -> dict[int, tuple[str, ...]]:
    """Reduce inter-layer crossings with deterministic Sugiyama sweeps."""

    ordered = {layer: list(items) for layer, items in layers.items()}
    for _iteration in range(4):
        for layer in sorted(ordered):
            current = ordered[layer]
            old_rank = {item: index for index, item in enumerate(current)}
            positions = {
                item: index / max(1, len(items) - 1)
                for other_layer, items in ordered.items()
                if other_layer < layer
                for index, item in enumerate(items)
            }
            current.sort(
                key=lambda item: _barycentric_key(
                    item,
                    adjacency,
                    positions,
                    old_rank,
                )
            )
        for layer in sorted(ordered, reverse=True):
            current = ordered[layer]
            old_rank = {item: index for index, item in enumerate(current)}
            positions = {
                item: index / max(1, len(items) - 1)
                for other_layer, items in ordered.items()
                if other_layer > layer
                for index, item in enumerate(items)
            }
            current.sort(
                key=lambda item: _barycentric_key(
                    item,
                    adjacency,
                    positions,
                    old_rank,
                )
            )
    return {layer: tuple(items) for layer, items in ordered.items()}


def _barycentric_key(
    item: str,
    adjacency: dict[str, set[str]],
    positions: dict[str, float],
    old_rank: dict[str, int],
) -> tuple[int, float, int, str]:
    """Return stable lane-order priority from already ordered neighbors."""

    neighbor_positions = [
        positions[neighbor]
        for neighbor in adjacency.get(item, set())
        if neighbor in positions
    ]
    return (
        0 if neighbor_positions else 1,
        (
            sum(neighbor_positions) / len(neighbor_positions)
            if neighbor_positions
            else float(old_rank[item])
        ),
        old_rank[item],
        item,
    )


def _translate_placements(
    placements: list[DevicePlacement] | tuple[DevicePlacement, ...],
    *,
    dx: int = 0,
    dy: int = 0,
) -> tuple[DevicePlacement, ...]:
    """Translate immutable placements without changing device orientation."""

    return tuple(
        replace(
            placement,
            center=GridPoint(
                placement.center.x + dx,
                placement.center.y + dy,
            ),
        )
        for placement in placements
    )


def _find_transmission_gate_placement_motifs(
    state: SchematicState,
) -> tuple[_TransmissionGatePlacementMotif, ...]:
    """Recognize pass-gate pairs before generic static-network matching."""

    pmos = sorted(
        (
            primitive
            for primitive in state.problem.primitives
            if primitive.kind == DeviceKind.PMOS
        ),
        key=lambda primitive: primitive.name,
    )
    nmos = sorted(
        (
            primitive
            for primitive in state.problem.primitives
            if primitive.kind == DeviceKind.NMOS
        ),
        key=lambda primitive: primitive.name,
    )
    used_nmos: set[str] = set()
    motifs: list[_TransmissionGatePlacementMotif] = []
    for p_device in pmos:
        endpoints = frozenset((p_device.net_for("d"), p_device.net_for("s")))
        if len(endpoints) != 2:
            continue
        n_device = next(
            (
                candidate
                for candidate in nmos
                if candidate.name not in used_nmos
                and frozenset((candidate.net_for("d"), candidate.net_for("s")))
                == endpoints
            ),
            None,
        )
        if n_device is None:
            continue
        left, right = sorted(endpoints)
        motifs.append(
            _TransmissionGatePlacementMotif(
                pmos=p_device,
                nmos=n_device,
                endpoints=(left, right),
            )
        )
        used_nmos.add(n_device.name)
    return tuple(motifs)


def _active_rail_nets(
    state: SchematicState,
    role: NetRole,
) -> tuple[str, ...]:
    """Return role-matched rails that touch MOS source/drain terminals."""

    return tuple(
        net.name
        for net in state.problem.nets
        if net.role == role
        and any(
            primitive.kind in {DeviceKind.PMOS, DeviceKind.NMOS}
            and pin.net == net.name
            and pin.terminal in {"d", "s"}
            for primitive in state.problem.primitives
            for pin in primitive.pins
        )
    )


def _find_static_placement_motifs(
    state: SchematicState,
    *,
    excluded: frozenset[str] = frozenset(),
) -> tuple[_StaticPlacementMotif, ...]:
    """Recognize complementary pull-up/pull-down networks by output net."""

    power_nets = _active_rail_nets(state, NetRole.POWER)
    ground_nets = _active_rail_nets(state, NetRole.GROUND)
    if len(power_nets) != 1 or len(ground_nets) != 1:
        return ()
    pmos = tuple(
        primitive
        for primitive in state.problem.primitives
        if primitive.kind == DeviceKind.PMOS and primitive.name not in excluded
    )
    nmos = tuple(
        primitive
        for primitive in state.problem.primitives
        if primitive.kind == DeviceKind.NMOS and primitive.name not in excluded
    )
    motifs: list[_StaticPlacementMotif] = []
    for output_net in sorted(
        net.name for net in state.problem.nets if net.role == NetRole.SIGNAL
    ):
        p_options = _network_order_options(pmos, power_nets[0], output_net)
        n_options = _network_order_options(nmos, output_net, ground_nets[0])
        matches: list[_StaticPlacementMotif] = []
        for p_order in p_options:
            p_gates = tuple(sorted(item.net_for("g") for item, _top in p_order))
            for n_order in n_options:
                n_gates = tuple(sorted(item.net_for("g") for item, _top in n_order))
                if p_gates != n_gates:
                    continue
                matches.append(
                    _StaticPlacementMotif(
                        output=output_net,
                        inputs=tuple(sorted(set(p_gates))),
                        p_order=p_order,
                        n_order=n_order,
                    )
                )
        if matches:
            motifs.append(
                min(
                    matches,
                    key=lambda motif: (
                        len(motif.devices),
                        tuple(sorted(motif.devices)),
                    ),
                )
            )
    return tuple(motifs)


def _find_master_slave_dff_placement_motif(
    state: SchematicState,
    static_motifs: tuple[_StaticPlacementMotif, ...],
    transmission_gates: tuple[_TransmissionGatePlacementMotif, ...],
) -> _MasterSlaveDffPlacementMotif | None:
    """Bind a two-phase register from topology instead of cell/device names."""

    inverters = tuple(
        motif
        for motif in static_motifs
        if len(motif.inputs) == 1
        and len(motif.p_order) == 1
        and len(motif.n_order) == 1
    )
    inverter_by_relation = {
        (motif.inputs[0], motif.output): motif for motif in inverters
    }
    reciprocal_pairs = sorted(
        {
            tuple(sorted((input_net, output_net)))
            for input_net, output_net in inverter_by_relation
            if (output_net, input_net) in inverter_by_relation
        }
    )
    if len(reciprocal_pairs) != 2 or len(transmission_gates) != 2:
        return None

    external_signals = {
        net.name
        for net in state.problem.nets
        if net.role == NetRole.SIGNAL and net.is_port
    }
    standalone = tuple(
        motif
        for motif in inverters
        if tuple(sorted((motif.inputs[0], motif.output))) not in reciprocal_pairs
    )
    clock_inverter = next(
        (
            motif
            for motif in standalone
            if motif.inputs[0] in external_signals
            and motif.output not in external_signals
            and all(
                {gate.pmos.net_for("g"), gate.nmos.net_for("g")}
                == {motif.inputs[0], motif.output}
                for gate in transmission_gates
            )
        ),
        None,
    )
    if clock_inverter is None:
        return None

    latch_nets = tuple(frozenset(pair) for pair in reciprocal_pairs)
    for master_nets, slave_nets in itertools.permutations(latch_nets, 2):
        output_states = slave_nets & external_signals
        if len(output_states) != 1:
            continue
        for input_gate, transfer_gate in itertools.permutations(transmission_gates, 2):
            input_endpoints = frozenset(input_gate.endpoints)
            transfer_endpoints = frozenset(transfer_gate.endpoints)
            sampled_state = input_endpoints & master_nets
            data_ports = input_endpoints & external_signals
            transfer_master = transfer_endpoints & master_nets
            transfer_slave = transfer_endpoints & slave_nets
            if (
                len(sampled_state) != 1
                or len(data_ports) != 1
                or len(transfer_master) != 1
                or len(transfer_slave) != 1
            ):
                continue
            master_state = next(iter(sampled_state))
            slave_state = next(iter(transfer_slave))
            if next(iter(transfer_master)) != master_state:
                continue
            if slave_state != next(iter(output_states)):
                continue
            master_complement = next(iter(master_nets - {master_state}))
            slave_complement = next(iter(slave_nets - {slave_state}))
            master_forward = inverter_by_relation.get((master_state, master_complement))
            master_feedback = inverter_by_relation.get(
                (master_complement, master_state)
            )
            slave_forward = inverter_by_relation.get((slave_state, slave_complement))
            slave_feedback = inverter_by_relation.get((slave_complement, slave_state))
            if any(
                item is None
                for item in (
                    master_forward,
                    master_feedback,
                    slave_forward,
                    slave_feedback,
                )
            ):
                continue
            assert master_forward is not None
            assert master_feedback is not None
            assert slave_forward is not None
            assert slave_feedback is not None
            return _MasterSlaveDffPlacementMotif(
                clock_inverter=clock_inverter,
                input_gate=input_gate,
                master=_LatchPlacementMotif(
                    state=master_state,
                    complement=master_complement,
                    forward=master_forward,
                    feedback=master_feedback,
                ),
                transfer_gate=transfer_gate,
                slave=_LatchPlacementMotif(
                    state=slave_state,
                    complement=slave_complement,
                    forward=slave_forward,
                    feedback=slave_feedback,
                ),
            )
    return None


def _find_tg_mux_bank_placement_motif(
    state: SchematicState,
    static_motifs: tuple[_StaticPlacementMotif, ...],
    transmission_gates: tuple[_TransmissionGatePlacementMotif, ...],
) -> _TgMuxBankPlacementMotif | None:
    """Recognize one or more 2:1 TG mux lanes by topology alone."""

    inverters = tuple(
        motif
        for motif in static_motifs
        if len(motif.inputs) == 1
        and len(motif.p_order) == 1
        and len(motif.n_order) == 1
    )
    inverter_relations = {(motif.inputs[0], motif.output): motif for motif in inverters}
    static_flow: nx.DiGraph[str] = nx.DiGraph()
    for motif in static_motifs:
        static_flow.add_edges_from(
            (input_net, motif.output) for input_net in motif.inputs
        )
    lane_by_devices: dict[frozenset[str], _TgMuxLanePlacementMotif] = {}
    for first_gate, second_gate in itertools.combinations(transmission_gates, 2):
        shared_endpoints = set(first_gate.endpoints) & set(second_gate.endpoints)
        if len(shared_endpoints) != 1:
            continue
        mux_output = next(iter(shared_endpoints))
        first_data = next(iter(set(first_gate.endpoints) - {mux_output}))
        second_data = next(iter(set(second_gate.endpoints) - {mux_output}))
        if first_data == second_data:
            continue

        first_p_gate = first_gate.pmos.net_for("g")
        first_n_gate = first_gate.nmos.net_for("g")
        second_p_gate = second_gate.pmos.net_for("g")
        second_n_gate = second_gate.nmos.net_for("g")
        if (
            first_p_gate != second_n_gate
            or first_n_gate != second_p_gate
            or first_p_gate == first_n_gate
        ):
            continue
        phase_nets = frozenset((first_p_gate, first_n_gate))
        select_inverters = tuple(
            motif
            for motif in inverters
            if frozenset((motif.inputs[0], motif.output)) == phase_nets
            and state.problem.net(motif.inputs[0]).is_port
            and not state.problem.net(motif.output).is_port
        )
        if len(select_inverters) != 1:
            continue
        select_inverter = select_inverters[0]
        select = select_inverter.inputs[0]
        select_bar = select_inverter.output
        if (
            first_gate.nmos.net_for("g") == select
            and first_gate.pmos.net_for("g") == select_bar
        ):
            high_gate, data_when_high = first_gate, first_data
            low_gate, data_when_low = second_gate, second_data
        elif (
            second_gate.nmos.net_for("g") == select
            and second_gate.pmos.net_for("g") == select_bar
        ):
            high_gate, data_when_high = second_gate, second_data
            low_gate, data_when_low = first_gate, first_data
        else:
            continue

        output_inverters = tuple(
            motif
            for motif in inverters
            if motif.inputs == (mux_output,)
            and state.problem.net(motif.output).is_port
            and (motif.output, mux_output) not in inverter_relations
            and not nx.has_path(static_flow, motif.output, mux_output)
        )
        if len(output_inverters) != 1:
            continue
        output_inverter = output_inverters[0]
        lane = _TgMuxLanePlacementMotif(
            select=select,
            select_bar=select_bar,
            data_when_low=data_when_low,
            data_when_high=data_when_high,
            mux_output=mux_output,
            output=output_inverter.output,
            select_inverter=select_inverter,
            low_gate=low_gate,
            high_gate=high_gate,
            output_inverter=output_inverter,
        )
        if len(lane.devices) == 8:
            lane_by_devices[lane.devices] = lane

    lane_groups: dict[tuple[str, str], list[_TgMuxLanePlacementMotif]] = defaultdict(
        list
    )
    for lane in lane_by_devices.values():
        lane_groups[lane.data_key].append(lane)
    expected_devices = {primitive.name for primitive in state.problem.primitives}
    banks: list[_TgMuxBankPlacementMotif] = []
    for data_key, candidates in lane_groups.items():
        lanes = tuple(
            sorted(
                candidates,
                key=lambda lane: (
                    state.problem.ports.index(lane.output),
                    lane.output,
                ),
            )
        )
        lane_devices: set[str] = set()
        overlapping_lanes = False
        for lane in lanes:
            if not lane.devices.isdisjoint(lane_devices):
                overlapping_lanes = True
                break
            lane_devices.update(lane.devices)
        if overlapping_lanes:
            continue

        available_sources = tuple(
            motif for motif in static_motifs if motif.devices.isdisjoint(lane_devices)
        )
        source_by_output: dict[str, list[_StaticPlacementMotif]] = defaultdict(list)
        for motif in available_sources:
            source_by_output[motif.output].append(motif)
        required_nets = list(data_key)
        data_sources: list[_StaticPlacementMotif] = []
        seen_source_outputs: set[str] = set()
        valid_sources = True
        while required_nets:
            net = required_nets.pop()
            if net in seen_source_outputs or state.problem.net(net).is_port:
                continue
            producers = source_by_output.get(net, [])
            if len(producers) != 1:
                valid_sources = False
                break
            producer = producers[0]
            data_sources.append(producer)
            seen_source_outputs.add(net)
            required_nets.extend(producer.inputs)
        if not valid_sources:
            continue
        bank = _TgMuxBankPlacementMotif(
            data_sources=tuple(
                sorted(
                    data_sources, key=lambda motif: (motif.output, min(motif.devices))
                )
            ),
            lanes=lanes,
        )
        if bank.devices == expected_devices:
            banks.append(bank)

    if not banks:
        return None
    return min(
        banks,
        key=lambda bank: (
            -len(bank.lanes),
            tuple(lane.output for lane in bank.lanes),
        ),
    )


def _find_tg_mux_tree_placement_motif(
    state: SchematicState,
    static_motifs: tuple[_StaticPlacementMotif, ...],
    transmission_gates: tuple[_TransmissionGatePlacementMotif, ...],
) -> _TgMuxTreePlacementMotif | None:
    """Recognize a rooted pass-gate tree between data and output inverters."""

    if len(transmission_gates) < 2:
        return None
    graph: nx.Graph[str] = nx.Graph()
    for gate in transmission_gates:
        left, right = gate.endpoints
        if graph.has_edge(left, right):
            return None
        graph.add_edge(left, right)
    if not nx.is_tree(graph):
        return None

    output_candidates = sorted(
        (
            motif
            for motif in static_motifs
            if len(motif.inputs) == 1
            and motif.inputs[0] in graph
            and motif.output in state.problem.ports
            and infer_port_side(state.problem, motif.output) == PortSide.RIGHT
        ),
        key=lambda motif: state.problem.ports.index(motif.output),
    )
    expected_devices = {primitive.name for primitive in state.problem.primitives}
    all_static_devices = frozenset(
        device for motif in static_motifs for device in motif.devices
    )
    for output_inverter in output_candidates:
        root_net = output_inverter.inputs[0]
        distances = dict(nx.single_source_shortest_path_length(graph, root_net))
        leaf_nets = tuple(
            sorted(
                (
                    net
                    for net, degree in graph.degree
                    if degree == 1 and net != root_net
                ),
                key=lambda net: net,
            )
        )
        if len(leaf_nets) < 2:
            continue

        data_sources: list[_StaticPlacementMotif] = []
        valid = True
        for leaf_net in leaf_nets:
            sources = [
                motif
                for motif in static_motifs
                if motif.output == leaf_net
                and motif != output_inverter
                and motif.inputs
                and all(
                    input_net in state.problem.ports
                    and infer_port_side(state.problem, input_net) == PortSide.LEFT
                    for input_net in motif.inputs
                )
            ]
            if len(sources) != 1:
                valid = False
                break
            data_sources.append(sources[0])
        if not valid:
            continue

        source_devices = frozenset(
            device for source in data_sources for device in source.devices
        )
        control_candidates = tuple(
            motif
            for motif in static_motifs
            if motif != output_inverter
            and motif.devices.isdisjoint(source_devices)
            and len(motif.inputs) == 1
            and motif.inputs[0] in state.problem.ports
        )
        controls: set[_StaticPlacementMotif] = set()
        for gate in transmission_gates:
            gate_controls = frozenset((gate.pmos.net_for("g"), gate.nmos.net_for("g")))
            matches = [
                motif
                for motif in control_candidates
                if frozenset((*motif.inputs, motif.output)) == gate_controls
            ]
            if len(matches) != 1:
                valid = False
                break
            controls.add(matches[0])
        if not valid:
            continue

        used_static_devices = (
            output_inverter.devices
            | source_devices
            | frozenset(device for control in controls for device in control.devices)
        )
        if used_static_devices != all_static_devices:
            continue
        tree = _TgMuxTreePlacementMotif(
            root_net=root_net,
            output_inverter=output_inverter,
            data_sources=tuple(
                sorted(
                    data_sources,
                    key=lambda motif: (
                        min(
                            state.problem.ports.index(net)
                            for net in motif.inputs
                            if net in state.problem.ports
                        ),
                        motif.output,
                    ),
                )
            ),
            control_inverters=tuple(
                sorted(
                    controls,
                    key=lambda motif: (
                        state.problem.ports.index(motif.inputs[0]),
                        motif.output,
                    ),
                )
            ),
            pass_gates=transmission_gates,
            distances=tuple(sorted(distances.items())),
        )
        if tree.devices == expected_devices:
            return tree
    return None


def _place_tg_mux_tree(
    tree: _TgMuxTreePlacementMotif,
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...]:
    """Place conditioned leaves, pass gates, and output as a balanced tree."""

    geometry = rules.geometry
    row_delta = geometry.n_row - geometry.p_row
    data_delta = geometry.data_axis - geometry.p_row
    lane_stride = max(11, row_delta + 7)
    # Remote TG consumers are represented by checked labels.  Keep their
    # phase generators in one input-side control bank instead of spreading
    # them across the data-tree stages that no longer own a physical wire.
    control_stride = max(10, row_delta + 6)
    first_data_p_row = (
        geometry.n_row + max(0, len(tree.control_inverters) - 1) * control_stride + 5
    )
    source_x = 5
    stage_pitch = max(8, geometry.motif_pitch + 4)
    distances = dict(tree.distances)
    max_distance = max(distances.values())

    graph: nx.Graph[str] = nx.Graph()
    gate_by_edge: dict[frozenset[str], _TransmissionGatePlacementMotif] = {}
    for gate in tree.pass_gates:
        edge = frozenset(gate.endpoints)
        gate_by_edge[edge] = gate
        graph.add_edge(*gate.endpoints)

    net_y: dict[str, int] = {}
    placements: list[DevicePlacement] = []
    for index, source in enumerate(tree.data_sources):
        p_row = first_data_p_row + index * lane_stride
        lane_geometry = replace(
            geometry,
            p_row=p_row,
            data_axis=p_row + data_delta,
            n_row=p_row + row_delta,
        )
        source_placements, _width = _place_static_motif(
            source,
            x_cursor=source_x,
            geometry=lane_geometry,
        )
        placements.extend(source_placements)
        net_y[source.output] = lane_geometry.data_axis

    for distance in range(max_distance - 1, -1, -1):
        for net, net_distance in sorted(distances.items()):
            if net_distance != distance:
                continue
            child_y = [
                net_y[neighbor]
                for neighbor in graph.neighbors(net)
                if distances[neighbor] > distance and neighbor in net_y
            ]
            if child_y:
                net_y[net] = round(sum(child_y) / len(child_y))

    for edge, gate in sorted(
        gate_by_edge.items(),
        key=lambda item: (
            -max(distances[net] for net in item[0]),
            tuple(sorted(item[0])),
        ),
    ):
        child = max(edge, key=lambda net: (distances[net], net))
        child_distance = distances[child]
        stage = max_distance - child_distance + 1
        data_y = net_y[child]
        lane_geometry = replace(
            geometry,
            p_row=data_y - data_delta,
            data_axis=data_y,
            n_row=data_y - data_delta + row_delta,
        )
        gate_placements, _width = _place_transmission_gate_motif(
            gate,
            x_cursor=source_x + stage * stage_pitch,
            net_depths={child: 0},
            rules=rules,
            left_net=child,
            geometry=lane_geometry,
        )
        placements.extend(gate_placements)

    control_order = {
        control: index
        for index, control in enumerate(
            sorted(tree.control_inverters, key=lambda motif: motif.inputs)
        )
    }
    for control in tree.control_inverters:
        control_p_row = geometry.p_row + control_order[control] * control_stride
        control_geometry = replace(
            geometry,
            p_row=control_p_row,
            data_axis=control_p_row + data_delta,
            n_row=control_p_row + row_delta,
        )
        control_placements, _width = _place_static_motif(
            control,
            x_cursor=source_x,
            geometry=control_geometry,
        )
        placements.extend(control_placements)

    root_y = net_y[tree.root_net]
    output_p_row = root_y - data_delta
    output_geometry = replace(
        geometry,
        p_row=output_p_row,
        data_axis=root_y,
        n_row=output_p_row + row_delta,
    )
    output_placements, _width = _place_static_motif(
        tree.output_inverter,
        x_cursor=source_x + (max_distance + 1) * stage_pitch,
        geometry=output_geometry,
    )
    placements.extend(output_placements)
    return tuple(sorted(placements, key=lambda placement: placement.device))


def _place_tg_mux_bank(
    bank: _TgMuxBankPlacementMotif,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...] | None:
    """Place a shared data core beside translated selector-lane templates."""

    geometry = rules.geometry
    data_when_low, data_when_high = bank.lanes[0].data_key
    source_chains = _tg_mux_source_chains(bank)
    if source_chains is None:
        return None

    lane_stride = max(15, geometry.n_row - geometry.p_row + 11)
    source_x = 5
    source_stage_pitch = max(6, geometry.motif_pitch + 2)
    source_depth = max((len(chain) for chain in source_chains), default=0)
    select_x = source_x + source_depth * source_stage_pitch + 3
    tg_x = select_x + geometry.motif_pitch + 1
    output_x = tg_x + geometry.motif_pitch + 1
    placements: list[DevicePlacement] = []

    high_p_row = max(1, geometry.p_row - 2)
    high_geometry = replace(
        geometry,
        parallel_pitch=max(3, geometry.parallel_pitch - 1),
        p_row=high_p_row,
        data_axis=high_p_row + 2,
        n_row=high_p_row + 3,
    )
    low_p_row = geometry.n_row + 6 + lane_stride * max(0, len(bank.lanes) - 2)
    low_geometry = replace(
        geometry,
        parallel_pitch=max(3, geometry.parallel_pitch - 1),
        p_row=low_p_row,
        data_axis=low_p_row + 4,
        n_row=low_p_row + 7,
    )
    chain_by_data = dict(
        zip((data_when_low, data_when_high), source_chains, strict=True)
    )
    for data_net, source_geometry in (
        (data_when_high, high_geometry),
        (data_when_low, low_geometry),
    ):
        for stage_index, source in enumerate(chain_by_data[data_net]):
            source_placements, _width = _place_static_motif(
                source,
                x_cursor=source_x + source_stage_pitch * stage_index,
                geometry=source_geometry,
            )
            placements.extend(source_placements)

    for index, lane in enumerate(bank.lanes):
        y_offset = lane_stride * index
        lane_geometry = replace(
            geometry,
            p_row=geometry.p_row + y_offset,
            data_axis=geometry.data_axis + y_offset,
            n_row=geometry.n_row + y_offset,
        )
        select_placements, _width = _place_static_motif(
            lane.select_inverter,
            x_cursor=select_x,
            geometry=lane_geometry,
        )
        output_placements, _width = _place_static_motif(
            lane.output_inverter,
            x_cursor=output_x,
            geometry=lane_geometry,
        )
        placements.extend((*select_placements, *output_placements))
        placements.extend(
            _place_tg_pair_at(
                lane.high_gate,
                x=tg_x,
                p_y=lane_geometry.p_row - 3,
                n_y=lane_geometry.p_row,
                left_net=lane.data_when_high,
                rules=rules,
            )
        )
        placements.extend(
            _place_tg_pair_at(
                lane.low_gate,
                x=tg_x,
                p_y=lane_geometry.n_row + 1,
                n_y=lane_geometry.n_row + 4,
                left_net=lane.data_when_low,
                rules=rules,
            )
        )

    return tuple(sorted(placements, key=lambda placement: placement.device))


def _tg_mux_source_chains(
    bank: _TgMuxBankPlacementMotif,
) -> (
    tuple[
        tuple[_StaticPlacementMotif, ...],
        tuple[_StaticPlacementMotif, ...],
    ]
    | None
):
    """Return disjoint upstream-to-downstream chains for both mux data nets."""

    source_by_output = {source.output: source for source in bank.data_sources}
    chains: list[tuple[_StaticPlacementMotif, ...]] = []
    used_devices: set[str] = set()
    for data_net in bank.lanes[0].data_key:
        downstream_first: list[_StaticPlacementMotif] = []
        current = data_net
        seen_outputs: set[str] = set()
        while current in source_by_output:
            if current in seen_outputs:
                return None
            seen_outputs.add(current)
            source = source_by_output[current]
            if not source.devices.isdisjoint(used_devices):
                return None
            downstream_first.append(source)
            upstream = tuple(
                input_net
                for input_net in source.inputs
                if input_net in source_by_output
            )
            if len(upstream) > 1:
                return None
            if not upstream:
                break
            current = upstream[0]
        chain = tuple(reversed(downstream_first))
        used_devices.update(device for source in chain for device in source.devices)
        chains.append(chain)
    expected_devices = {
        device for source in bank.data_sources for device in source.devices
    }
    if used_devices != expected_devices:
        return None
    return chains[0], chains[1]


def _place_tg_pair_at(
    motif: _TransmissionGatePlacementMotif,
    *,
    x: int,
    p_y: int,
    n_y: int,
    left_net: str,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, DevicePlacement]:
    """Place one horizontal TG pair at explicit symmetric row coordinates."""

    p_orientation, n_orientation = _transmission_gate_orientations(
        motif.pmos,
        motif.nmos,
        left_net,
        mirrored=rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MIRROR),
    )
    return (
        DevicePlacement(
            device=motif.pmos.name,
            center=GridPoint(x, p_y),
            orientation=p_orientation,
        ),
        DevicePlacement(
            device=motif.nmos.name,
            center=GridPoint(x, n_y),
            orientation=n_orientation,
        ),
    )


def _place_master_slave_dff(
    motif: _MasterSlaveDffPlacementMotif,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...]:
    """Place two reciprocal latches with identical mirrored templates."""

    geometry = rules.geometry
    pitch = geometry.motif_pitch
    columns = tuple(5 + pitch * index for index in range(6))
    clock_x = columns[0] - pitch
    placements: list[DevicePlacement] = []
    input_placements, _width = _place_transmission_gate_motif(
        motif.input_gate,
        x_cursor=columns[0],
        net_depths={motif.master.state: 1},
        rules=rules,
        left_net=next(
            net for net in motif.input_gate.endpoints if net != motif.master.state
        ),
    )
    placements.extend(input_placements)
    clock_offset = geometry.motif_pitch + 1
    clock_geometry = replace(
        geometry,
        p_row=geometry.p_row - clock_offset,
        n_row=geometry.n_row - clock_offset,
        data_axis=geometry.data_axis - clock_offset,
    )
    clock_placements, _width = _place_static_motif(
        motif.clock_inverter,
        x_cursor=clock_x,
        geometry=clock_geometry,
    )
    placements.extend(clock_placements)
    for latch, forward_x, feedback_x in (
        (motif.master, columns[1], columns[2]),
        (motif.slave, columns[4], columns[5]),
    ):
        forward, _width = _place_static_motif(
            latch.forward,
            x_cursor=forward_x,
            geometry=geometry,
        )
        feedback, _width = _place_static_motif(
            latch.feedback,
            x_cursor=feedback_x,
            geometry=geometry,
        )
        placements.extend((*forward, *feedback))
    transfer_placements, _width = _place_transmission_gate_motif(
        motif.transfer_gate,
        x_cursor=columns[3],
        net_depths={motif.master.state: 1, motif.slave.state: 2},
        rules=rules,
        left_net=motif.master.state,
    )
    placements.extend(transfer_placements)
    return tuple(sorted(placements, key=lambda placement: placement.device))


def _network_order_options(
    primitives: tuple[Primitive, ...],
    start_net: str,
    end_net: str,
) -> tuple[_NetworkOrder, ...]:
    """Enumerate small pure-series/parallel networks between two nets."""

    options: list[_NetworkOrder] = []
    ordered = tuple(sorted(primitives, key=lambda primitive: primitive.name))
    for size in range(1, min(4, len(ordered)) + 1):
        for subset in itertools.combinations(ordered, size):
            order = _diffusion_order(subset, start_net, end_net)
            if order is not None:
                options.append(order)
    return tuple(options)


def _compound_net_depths(
    state: SchematicState,
    motifs: tuple[_PlacementMotif, ...],
) -> dict[str, int]:
    """Propagate approximate left-to-right data depth through motif edges."""

    depths = {
        net.name: 0
        for net in state.problem.nets
        if net.role == NetRole.SIGNAL
        and net.is_port
        and infer_port_side(state.problem, net.name) == PortSide.LEFT
    }
    for _iteration in range(max(1, len(motifs) * 3)):
        changed = False
        for motif in motifs:
            if isinstance(motif, _StaticPlacementMotif):
                if motif.inputs and all(net in depths for net in motif.inputs):
                    changed |= _set_min_depth(
                        depths,
                        motif.output,
                        max(depths[net] for net in motif.inputs) + 1,
                    )
                continue
            left, right = motif.endpoints
            if left in depths:
                changed |= _set_min_depth(depths, right, depths[left] + 1)
            if right in depths:
                changed |= _set_min_depth(depths, left, depths[right] + 1)
        if not changed:
            break
    return depths


def _set_min_depth(depths: dict[str, int], net: str, depth: int) -> bool:
    """Set a newly discovered smaller net depth."""

    current = depths.get(net)
    if current is not None and current <= depth:
        return False
    depths[net] = depth
    return True


def _motif_depth(motif: _PlacementMotif, depths: dict[str, int]) -> int:
    """Return the approximate data depth used for motif ordering."""

    if isinstance(motif, _StaticPlacementMotif):
        return depths.get(motif.output, 10_000)
    known = [depths[net] for net in motif.endpoints if net in depths]
    # A pass gate belongs after its known source endpoint.  Using the minimum
    # places it in the same column as the source inverter and flattens a mux
    # tree into one long row.
    return max(known, default=10_000)


def _place_static_motif(
    motif: _StaticPlacementMotif,
    *,
    x_cursor: int,
    geometry: GeometryProfile,
    mirror_gate: bool = False,
) -> tuple[tuple[DevicePlacement, ...], int]:
    """Place one static motif using compact parallel rows and series stacks."""

    column_count = max(len(motif.p_order), len(motif.n_order), 1)
    columns = tuple(
        x_cursor + geometry.parallel_pitch * index for index in range(column_count)
    )
    center_x = columns[(len(columns) - 1) // 2]
    p_primitives = tuple(item for item, _top in motif.p_order)
    n_primitives = tuple(item for item, _top in motif.n_order)
    p_parallel = (
        len(
            {
                frozenset((primitive.net_for("d"), primitive.net_for("s")))
                for primitive in p_primitives
            }
        )
        == 1
    )
    placements: list[DevicePlacement] = []
    for index, (primitive, top_net) in enumerate(motif.p_order):
        placements.append(
            DevicePlacement(
                device=primitive.name,
                center=GridPoint(
                    columns[index] if p_parallel else center_x,
                    geometry.p_row
                    + (0 if p_parallel else geometry.stack_pitch * index),
                ),
                orientation=_vertical_orientation(
                    primitive,
                    top_net,
                    mirror_gate=mirror_gate,
                ),
            )
        )
    p_bottom = max(placement.center.y for placement in placements) + 1
    n_start_y = max(geometry.n_row, p_bottom + geometry.stack_pitch)
    n_parallel = (
        len(
            {
                frozenset((primitive.net_for("d"), primitive.net_for("s")))
                for primitive in n_primitives
            }
        )
        == 1
    )
    for index, (primitive, top_net) in enumerate(motif.n_order):
        placements.append(
            DevicePlacement(
                device=primitive.name,
                center=GridPoint(
                    columns[index] if n_parallel else center_x,
                    n_start_y + (0 if n_parallel else geometry.stack_pitch * index),
                ),
                orientation=_vertical_orientation(
                    primitive,
                    top_net,
                    mirror_gate=mirror_gate,
                ),
            )
        )
    return (
        tuple(placements),
        geometry.parallel_pitch * (column_count - 1) + geometry.motif_pitch,
    )


def _place_transmission_gate_motif(
    motif: _TransmissionGatePlacementMotif,
    *,
    x_cursor: int,
    net_depths: dict[str, int],
    rules: DrawingRuleSet,
    left_net: str | None = None,
    geometry: GeometryProfile | None = None,
) -> tuple[tuple[DevicePlacement, ...], int]:
    """Place and rotate one transmission-gate motif horizontally."""

    resolved_geometry = geometry or rules.geometry
    resolved_left_net = left_net or min(
        motif.endpoints,
        key=lambda net: (net_depths.get(net, 10_000), net),
    )
    p_orientation, n_orientation = _transmission_gate_orientations(
        motif.pmos,
        motif.nmos,
        resolved_left_net,
        mirrored=rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MIRROR),
    )
    return (
        (
            DevicePlacement(
                device=motif.pmos.name,
                center=GridPoint(x_cursor, resolved_geometry.p_row),
                orientation=p_orientation,
            ),
            DevicePlacement(
                device=motif.nmos.name,
                center=GridPoint(x_cursor, resolved_geometry.n_row),
                orientation=n_orientation,
            ),
        ),
        resolved_geometry.motif_pitch,
    )


def _static_cmos_placements(
    state: SchematicState,
    geometry: GeometryProfile,
) -> tuple[DevicePlacement, ...] | None:
    """Return a conventional layout for one complementary static CMOS gate."""

    if any(
        primitive.kind not in {DeviceKind.PMOS, DeviceKind.NMOS}
        for primitive in state.problem.primitives
    ):
        return None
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
    power_nets = _active_rail_nets(state, NetRole.POWER)
    ground_nets = _active_rail_nets(state, NetRole.GROUND)
    output_nets = tuple(
        net.name
        for net in state.problem.nets
        if net.role == NetRole.SIGNAL
        and net.is_port
        and infer_port_side(state.problem, net.name) == PortSide.RIGHT
    )
    if not pmos or not nmos or len(power_nets) != 1 or len(ground_nets) != 1:
        return None
    if len(output_nets) != 1:
        return None
    output = output_nets[0]
    p_order = _diffusion_order(pmos, power_nets[0], output)
    n_order = _diffusion_order(nmos, output, ground_nets[0])
    if p_order is None or n_order is None:
        return None

    column_count = max(len(p_order), len(n_order), 1)
    columns = tuple(
        5 + geometry.parallel_pitch * index for index in range(column_count)
    )
    center_x = columns[(len(columns) - 1) // 2]
    p_parallel = _is_parallel_network(pmos, power_nets[0], output)
    n_parallel = _is_parallel_network(nmos, output, ground_nets[0])
    placements: list[DevicePlacement] = []

    for index, (primitive, top_net) in enumerate(p_order):
        placements.append(
            DevicePlacement(
                device=primitive.name,
                center=GridPoint(
                    columns[index] if p_parallel else center_x,
                    geometry.p_row
                    + (0 if p_parallel else geometry.stack_pitch * index),
                ),
                orientation=_vertical_orientation(primitive, top_net),
            )
        )
    p_bottom = max(placement.center.y for placement in placements) + 1
    n_start_y = max(geometry.n_row, p_bottom + geometry.stack_pitch)
    for index, (primitive, top_net) in enumerate(n_order):
        placements.append(
            DevicePlacement(
                device=primitive.name,
                center=GridPoint(
                    columns[index] if n_parallel else center_x,
                    n_start_y + (0 if n_parallel else geometry.stack_pitch * index),
                ),
                orientation=_vertical_orientation(primitive, top_net),
            )
        )
    return tuple(sorted(placements, key=lambda item: item.device))


def _structured_cmos_placements(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...] | None:
    """Place generic CMOS blocks in a compact two-dimensional flow layout.

    This is the topology-aware fallback for cells that are too large for one
    static-gate template.  Recognized inverters and transmission gates remain
    atomic; residual devices are placed as small CMOS blocks.  Logic depth
    controls columns while blocks at the same depth occupy separate rows.
    """

    if any(
        primitive.kind not in {DeviceKind.PMOS, DeviceKind.NMOS}
        for primitive in state.problem.primitives
    ):
        return None
    analysis = analyze_structure(state)
    if not analysis.blocks:
        return None

    geometry = rules.geometry
    block_by_name = {block.name: block for block in analysis.blocks}
    initial_layers = _feedback_aware_structural_layers(state, analysis)
    adjacency: dict[str, set[str]] = {block.name: set() for block in analysis.blocks}
    for edge in analysis.edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    ordered_layers = _barycentric_layer_order(initial_layers, adjacency)

    layer_x: dict[int, int] = {}
    x_cursor = 5
    for depth in sorted(ordered_layers):
        layer_x[depth] = x_cursor
        width = max(
            (
                _structural_block_width(block_by_name[name], state, geometry)
                for name in ordered_layers[depth]
            ),
            default=geometry.motif_pitch,
        )
        x_cursor += width + 4

    row_delta = geometry.n_row - geometry.p_row
    data_delta = geometry.data_axis - geometry.p_row
    raw_by_layer: dict[int, list[DevicePlacement]] = defaultdict(list)
    spans: dict[int, tuple[int, int]] = {}
    for depth in sorted(ordered_layers):
        p_row = geometry.p_row
        for block_name in ordered_layers[depth]:
            lane_geometry = replace(
                geometry,
                p_row=p_row,
                data_axis=p_row + data_delta,
                n_row=p_row + row_delta,
            )
            block_placements = _place_structural_block(
                state,
                block_by_name[block_name],
                x=layer_x[depth],
                geometry=lane_geometry,
                rules=rules,
            )
            if block_placements is None:
                return None
            raw_by_layer[depth].extend(block_placements)
            p_row = max(item.center.y for item in block_placements) + 4
        spans[depth] = (
            min(item.center.y for item in raw_by_layer[depth]),
            max(item.center.y for item in raw_by_layer[depth]),
        )

    max_span = max((high - low for low, high in spans.values()), default=0)
    placements: list[DevicePlacement] = []
    for depth in sorted(raw_by_layer):
        low, high = spans[depth]
        target_low = geometry.p_row + (max_span - (high - low)) // 2
        placements.extend(
            _translate_placements(raw_by_layer[depth], dy=target_low - low)
        )

    placements.sort(key=lambda placement: placement.device)
    expected = {primitive.name for primitive in state.problem.primitives}
    if {placement.device for placement in placements} != expected:
        return None
    return tuple(placements)


def _feedback_aware_structural_layers(
    state: SchematicState,
    analysis: StructuralAnalysis,
) -> dict[int, list[str]]:
    """Expand feedback SCCs into readable left-to-right micro-layers."""

    block_by_name = {block.name: block for block in analysis.blocks}
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(block_by_name)
    graph.add_edges_from((edge.source, edge.target) for edge in analysis.edges)
    components = tuple(
        sorted(
            (
                frozenset(component)
                for component in nx.strongly_connected_components(graph)
            ),
            key=lambda component: min(component),
        )
    )
    component_of = {
        block_name: index
        for index, component in enumerate(components)
        for block_name in component
    }
    component_depth = {
        index: min(analysis.block_depths.get(block_name, 0) for block_name in component)
        for index, component in enumerate(components)
    }
    expand_component = {
        index: len(component) <= 4
        and all(
            block_by_name[block_name].kind != "transmission_gate"
            for block_name in component
        )
        for index, component in enumerate(components)
    }
    order_by_component = {
        index: (
            _linearize_feedback_component(
                state,
                analysis,
                graph,
                component,
            )
            if expand_component[index]
            else tuple(sorted(component))
        )
        for index, component in enumerate(components)
    }
    depth_span: dict[int, int] = defaultdict(lambda: 1)
    for index, order in order_by_component.items():
        depth = component_depth[index]
        span = len(order) if expand_component[index] else 1
        depth_span[depth] = max(depth_span[depth], span)
    depth_base: dict[int, int] = {}
    column_cursor = 0
    for depth in sorted(depth_span):
        depth_base[depth] = column_cursor
        column_cursor += depth_span[depth]

    layers: dict[int, list[str]] = defaultdict(list)
    for block_name in block_by_name:
        component_index = component_of[block_name]
        order = order_by_component[component_index]
        offset = order.index(block_name) if expand_component[component_index] else 0
        column = depth_base[component_depth[component_index]] + offset
        layers[column].append(block_name)
    return {
        column: [
            block.name
            for block in sorted(
                (block_by_name[name] for name in names),
                key=lambda block: (
                    _structural_port_rank(state, block),
                    block.feedback,
                    block.kind,
                    block.name,
                ),
            )
        ]
        for column, names in sorted(layers.items())
    }


def _linearize_feedback_component(
    state: SchematicState,
    analysis: StructuralAnalysis,
    graph: nx.DiGraph[str],
    component: frozenset[str],
) -> tuple[str, ...]:
    """Choose the least-backward linear view of one feedback component."""

    if len(component) == 1:
        return (next(iter(component)),)
    block_by_name = {block.name: block for block in analysis.blocks}
    internal_edges = tuple(
        edge
        for edge in analysis.edges
        if edge.source in component and edge.target in component
    )
    entry_weight = {
        block_name: 3
        * sum(
            net in state.problem.ports
            and infer_port_side(state.problem, net) == PortSide.LEFT
            for net in block_by_name[block_name].inputs
        )
        + sum(source not in component for source in graph.predecessors(block_name))
        for block_name in component
    }
    exit_weight = {
        block_name: 3
        * sum(
            net in state.problem.ports
            and infer_port_side(state.problem, net) == PortSide.RIGHT
            for net in block_by_name[block_name].outputs
        )
        + sum(target not in component for target in graph.successors(block_name))
        for block_name in component
    }
    if len(component) <= 8:
        candidate_orders = tuple(itertools.permutations(sorted(component)))
    else:
        start = max(component, key=lambda name: (entry_weight[name], name))
        candidate_orders = (
            tuple(nx.dfs_preorder_nodes(graph.subgraph(component), start)),
        )

    def order_key(order: tuple[str, ...]) -> tuple[int, int, int, tuple[str, ...]]:
        position = {block_name: index for index, block_name in enumerate(order)}
        backward = sum(
            position[edge.source] >= position[edge.target] for edge in internal_edges
        )
        boundary = sum(
            entry_weight[block_name] * position[block_name]
            + exit_weight[block_name] * (len(order) - 1 - position[block_name])
            for block_name in order
        )
        span = sum(
            abs(position[edge.target] - position[edge.source])
            for edge in internal_edges
        )
        return backward, boundary, span, order

    return min(candidate_orders, key=order_key)


def _structural_port_rank(state: SchematicState, block: StructuralBlock) -> int:
    """Prefer source-port order when seeding block lane order."""

    ranks = [
        state.problem.ports.index(net)
        for net in (*block.inputs, *block.outputs)
        if net in state.problem.ports
    ]
    return min(ranks, default=len(state.problem.ports) + 1)


def _structural_block_width(
    block: StructuralBlock,
    state: SchematicState,
    geometry: GeometryProfile,
) -> int:
    """Return conservative horizontal width for one structural block."""

    members = [state.problem.primitive(name) for name in block.members]
    diffusion_pair = (
        decompose_cmos_block(state.problem, block.members)
        if block.kind == "logic"
        else None
    )
    if diffusion_pair is not None:
        pitch = _structural_device_pitch(len(members), geometry)
        return pitch * (diffusion_pair.width - 1) + geometry.motif_pitch
    p_count = sum(item.kind == DeviceKind.PMOS for item in members)
    n_count = sum(item.kind == DeviceKind.NMOS for item in members)
    columns = max(p_count, n_count, 1)
    pitch = _structural_device_pitch(len(members), geometry)
    return pitch * (columns - 1) + geometry.motif_pitch


def _structural_device_pitch(member_count: int, geometry: GeometryProfile) -> int:
    """Reserve routing channels inside transistor-dense structural macros."""

    if member_count < 10:
        return geometry.parallel_pitch
    return max(6, geometry.parallel_pitch + 2)


def _place_structural_block(
    state: SchematicState,
    block: StructuralBlock,
    *,
    x: int,
    geometry: GeometryProfile,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...] | None:
    """Place one conservative macro in its local PMOS/NMOS lane pair."""

    members = [state.problem.primitive(name) for name in block.members]
    pmos = sorted(
        (item for item in members if item.kind == DeviceKind.PMOS),
        key=lambda item: (item.net_for("g"), item.name),
    )
    nmos = sorted(
        (item for item in members if item.kind == DeviceKind.NMOS),
        key=lambda item: (item.net_for("g"), item.name),
    )
    if len(pmos) + len(nmos) != len(members):
        return None
    if block.kind == "transmission_gate" and len(pmos) == 1 and len(nmos) == 1:
        p_device = pmos[0]
        n_device = nmos[0]
        endpoints = {p_device.net_for("d"), p_device.net_for("s")}
        left_net = min(
            endpoints,
            key=lambda net: (
                0
                if net in state.problem.ports
                and infer_port_side(state.problem, net) == PortSide.LEFT
                else 1,
                net,
            ),
        )
        p_orientation, n_orientation = _transmission_gate_orientations(
            p_device,
            n_device,
            left_net,
            mirrored=rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MIRROR),
        )
        return (
            DevicePlacement(
                device=p_device.name,
                center=GridPoint(x, geometry.p_row),
                orientation=p_orientation,
            ),
            DevicePlacement(
                device=n_device.name,
                center=GridPoint(x, geometry.n_row),
                orientation=n_orientation,
            ),
        )

    diffusion_pair = (
        decompose_cmos_block(state.problem, block.members)
        if block.kind == "logic"
        else None
    )
    if diffusion_pair is not None:
        return _place_complementary_diffusion_pair(
            state,
            diffusion_pair,
            x=x,
            geometry=geometry,
            member_count=len(members),
        )

    pitch = _structural_device_pitch(len(members), geometry)
    n_row = geometry.n_row + (2 if len(members) >= 10 else 0)
    placements = [
        DevicePlacement(
            device=primitive.name,
            center=GridPoint(x + pitch * index, geometry.p_row),
            orientation=_preferred_orientation(state, primitive),
        )
        for index, primitive in enumerate(pmos)
    ]
    placements.extend(
        DevicePlacement(
            device=primitive.name,
            center=GridPoint(x + pitch * index, n_row),
            orientation=_preferred_orientation(state, primitive),
        )
        for index, primitive in enumerate(nmos)
    )
    return tuple(placements)


def _place_complementary_diffusion_pair(
    state: SchematicState,
    pair: ComplementaryDiffusionPair,
    *,
    x: int,
    geometry: GeometryProfile,
    member_count: int,
) -> tuple[DevicePlacement, ...]:
    """Place a residual CMOS gate from its series-parallel diffusion trees."""

    pitch = _structural_device_pitch(member_count, geometry)
    stack_pitch = geometry.stack_pitch
    shared_width = pair.width
    pull_up_x_offset = (shared_width - pair.pull_up.width) // 2
    pull_down_x_offset = (shared_width - pair.pull_down.width) // 2
    pull_up_slots = layout_diffusion_topology(pair.pull_up.topology)
    pull_down_slots = layout_diffusion_topology(pair.pull_down.topology)
    pull_down_y = (
        geometry.p_row
        + (pair.pull_up.height - 1) * stack_pitch
        + (geometry.n_row - geometry.p_row)
    )
    placements: list[DevicePlacement] = []
    for slot in pull_up_slots:
        primitive = state.problem.primitive(slot.device)
        placements.append(
            DevicePlacement(
                device=slot.device,
                center=GridPoint(
                    x + (slot.x + pull_up_x_offset) * pitch,
                    geometry.p_row + slot.y * stack_pitch,
                ),
                orientation=_vertical_orientation(primitive, slot.start_net),
            )
        )
    for slot in pull_down_slots:
        primitive = state.problem.primitive(slot.device)
        placements.append(
            DevicePlacement(
                device=slot.device,
                center=GridPoint(
                    x + (slot.x + pull_down_x_offset) * pitch,
                    pull_down_y + slot.y * stack_pitch,
                ),
                orientation=_vertical_orientation(primitive, slot.start_net),
            )
        )
    return tuple(sorted(placements, key=lambda placement: placement.device))


def _transmission_gate_placements(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[DevicePlacement, ...] | None:
    """Recognize and horizontally orient one complementary transmission gate."""

    if len(state.problem.primitives) != 2:
        return None
    pmos = next(
        (
            primitive
            for primitive in state.problem.primitives
            if primitive.kind == DeviceKind.PMOS
        ),
        None,
    )
    nmos = next(
        (
            primitive
            for primitive in state.problem.primitives
            if primitive.kind == DeviceKind.NMOS
        ),
        None,
    )
    if pmos is None or nmos is None:
        return None
    endpoints = {pmos.net_for("d"), pmos.net_for("s")}
    if endpoints != {nmos.net_for("d"), nmos.net_for("s")} or len(endpoints) != 2:
        return None
    left = min(
        endpoints,
        key=lambda net: (
            infer_port_side(state.problem, net) != PortSide.LEFT,
            state.problem.ports.index(net) if net in state.problem.ports else 10_000,
            net,
        ),
    )
    p_orientation, n_orientation = _transmission_gate_orientations(
        pmos,
        nmos,
        left,
        mirrored=rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MIRROR),
    )
    return tuple(
        sorted(
            (
                DevicePlacement(
                    device=pmos.name,
                    center=GridPoint(6, rules.geometry.p_row),
                    orientation=p_orientation,
                ),
                DevicePlacement(
                    device=nmos.name,
                    center=GridPoint(6, rules.geometry.n_row),
                    orientation=n_orientation,
                ),
            ),
            key=lambda item: item.device,
        )
    )


def _diffusion_order(
    primitives: tuple[Primitive, ...],
    start_net: str,
    end_net: str,
) -> _NetworkOrder | None:
    """Order a pure parallel bank or a single diffusion chain."""

    if _is_parallel_network(primitives, start_net, end_net):
        return tuple(
            (primitive, start_net)
            for primitive in sorted(primitives, key=lambda item: item.name)
        )

    unused = set(primitives)
    current = start_net
    ordered: list[tuple[Primitive, str]] = []
    while unused and current != end_net:
        touching = [
            primitive
            for primitive in unused
            if current in {primitive.net_for("d"), primitive.net_for("s")}
        ]
        if len(touching) != 1:
            return None
        primitive = touching[0]
        endpoints = (primitive.net_for("d"), primitive.net_for("s"))
        following = endpoints[1] if endpoints[0] == current else endpoints[0]
        ordered.append((primitive, current))
        unused.remove(primitive)
        current = following
    if unused or current != end_net:
        return None
    return tuple(ordered)


def _is_parallel_network(
    primitives: tuple[Primitive, ...],
    start_net: str,
    end_net: str,
) -> bool:
    return all(
        {primitive.net_for("d"), primitive.net_for("s")} == {start_net, end_net}
        for primitive in primitives
    )


def _vertical_orientation(
    primitive: Primitive,
    top_net: str,
    *,
    mirror_gate: bool = False,
) -> Orientation:
    if primitive.net_for("d") == top_net:
        orientation = Orientation.NORMAL
    elif primitive.net_for("s") == top_net:
        orientation = Orientation.FLIP_VERTICAL
    else:
        raise ValueError(f"{primitive.name} does not touch {top_net}")
    if not mirror_gate:
        return orientation
    if orientation == Orientation.NORMAL:
        return Orientation.MIRROR_HORIZONTAL
    return Orientation.ROTATE_180


def _horizontal_orientation(primitive: Primitive, left_net: str) -> Orientation:
    if primitive.net_for("s") == left_net:
        return Orientation.ROTATE_90
    if primitive.net_for("d") == left_net:
        return Orientation.ROTATE_270
    raise ValueError(f"{primitive.name} does not touch {left_net}")


def _transmission_gate_orientations(
    pmos: Primitive,
    nmos: Primitive,
    left_net: str,
    *,
    mirrored: bool,
) -> tuple[Orientation, Orientation]:
    """Keep D/S endpoints aligned while placing both TG gates outside."""

    if not mirrored:
        return (
            _horizontal_orientation(pmos, left_net),
            _horizontal_orientation(nmos, left_net),
        )
    p_orientation = (
        Orientation.ROTATE_90
        if pmos.net_for("s") == left_net
        else Orientation.MIRROR_ROTATE_270
    )
    n_orientation = (
        Orientation.MIRROR_ROTATE_90
        if nmos.net_for("s") == left_net
        else Orientation.ROTATE_270
    )
    if left_net not in {
        pmos.net_for("d"),
        pmos.net_for("s"),
        nmos.net_for("d"),
        nmos.net_for("s"),
    }:
        raise ValueError(f"TG devices do not touch {left_net}")
    return p_orientation, n_orientation


def _master_slave_dff_motif(
    state: SchematicState,
) -> _MasterSlaveDffPlacementMotif | None:
    """Return the high-level DFF motif recognized from a placed problem."""

    transmission_gates = _find_transmission_gate_placement_motifs(state)
    excluded = frozenset(
        device for motif in transmission_gates for device in motif.devices
    )
    static_motifs = _find_static_placement_motifs(state, excluded=excluded)
    return _find_master_slave_dff_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )


def _tg_mux_bank_motif(
    state: SchematicState,
) -> _TgMuxBankPlacementMotif | None:
    """Return the high-level parallel TG-mux bank recognized from topology."""

    transmission_gates = _find_transmission_gate_placement_motifs(state)
    excluded = frozenset(
        device for motif in transmission_gates for device in motif.devices
    )
    static_motifs = _find_static_placement_motifs(state, excluded=excluded)
    return _find_tg_mux_bank_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )


def _tg_mux_tree_motif(
    state: SchematicState,
) -> _TgMuxTreePlacementMotif | None:
    """Return a rooted multi-level TG mux tree recognized from topology."""

    transmission_gates = _find_transmission_gate_placement_motifs(state)
    excluded = frozenset(
        device for motif in transmission_gates for device in motif.devices
    )
    static_motifs = _find_static_placement_motifs(state, excluded=excluded)
    return _find_tg_mux_tree_placement_motif(
        state,
        static_motifs,
        transmission_gates,
    )


def _long_gate_input_rule_plans(
    state: SchematicState,
    rules: DrawingRuleSet,
    *,
    selected_nets: frozenset[str],
) -> dict[str, _NetRoutingRulePlan]:
    """Replace only demonstrably long port leads with a local labelled tree.

    The device-side gate sinks remain physically connected.  Only the long
    boundary-to-first-gate segment is virtualized by two checked same-net
    labels, giving the negotiated router a reversible candidate rather than a
    cell-name-based decision.
    """

    plans: dict[str, _NetRoutingRulePlan] = {}
    terminal_owners: dict[GridPoint, set[str]] = defaultdict(set)
    for candidate in state.problem.nets:
        for _terminal, point in route_pin_points(state, candidate.name):
            terminal_owners[point].add(candidate.name)
    for net_name in sorted(selected_nets):
        if not supports_hybrid_gate_labels(state.problem, net_name):
            continue
        pins = tuple(route_pin_points(state, net_name))
        port_pin = next(
            (item for item in pins if item[0] == f"port:{net_name}"),
            None,
        )
        device_pins = tuple(item for item in pins if not item[0].startswith("port:"))
        if port_pin is None or len(device_pins) < 2:
            continue
        anchor_terminal, anchor_point = min(
            device_pins,
            key=lambda item: (port_pin[1].manhattan_distance(item[1]), item[0]),
        )
        seed_paths: tuple[WirePath, ...] = ()
        device_points = tuple(point for _terminal, point in device_pins)
        if (
            len({point.x for point in device_points}) == 1
            or len({point.y for point in device_points}) == 1
        ):
            candidate_paths = _bus_paths(device_pins)
            bus_points = {
                point
                for path in candidate_paths
                for edge in expand_path(path)
                for point in edge
            }
            if not any(
                terminal_owners.get(point, set()) - {net_name} for point in bus_points
            ):
                seed_paths = candidate_paths
                anchor_terminal = f"virtual:{net_name}:local"
                anchor_point = _pin_center(device_pins, rules.geometry.data_axis)
        wired_terminals = (
            frozenset(terminal for terminal, _point in device_pins)
            if seed_paths
            else frozenset()
        )
        local_labels = (
            (
                _PlannedLabel(
                    terminal=anchor_terminal,
                    point=anchor_point,
                    side=PortSide.LEFT,
                ),
            )
            if seed_paths
            else tuple(
                _PlannedLabel(terminal=terminal, point=point)
                for terminal, point in device_pins
            )
        )
        plans[net_name] = _NetRoutingRulePlan(
            wired_terminals=wired_terminals,
            labelled_pins=(
                _PlannedLabel(
                    terminal=port_pin[0],
                    point=port_pin[1],
                    side=state.port(net_name).side,
                ),
                *local_labels,
            ),
            seed_paths=seed_paths,
        )
    return plans


def _long_gate_input_nets(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> tuple[str, ...]:
    """Return gate-only input nets whose nearest device lead is visibly long."""

    if not rules.enables(DrawingRuleId.CONTROL_DATA_LABELS):
        return ()
    candidates: list[str] = []
    for net in state.problem.nets:
        if not supports_hybrid_gate_labels(state.problem, net.name):
            continue
        pins = tuple(route_pin_points(state, net.name))
        port_pin = next(
            (item for item in pins if item[0] == f"port:{net.name}"),
            None,
        )
        device_pins = tuple(item for item in pins if not item[0].startswith("port:"))
        if port_pin is None or len(device_pins) < 2:
            continue
        nearest_distance = min(
            port_pin[1].manhattan_distance(point) for _terminal, point in device_pins
        )
        if nearest_distance > 12:
            candidates.append(net.name)
    return tuple(sorted(candidates))


def _inverter_center_tap_rule_plans(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> dict[str, _NetRoutingRulePlan]:
    """Seed all recognized inverter inputs/outputs with centered pair buses."""

    if not rules.enables(DrawingRuleId.INVERTER_CENTER_TAP):
        return {}
    transmission_gates = _find_transmission_gate_placement_motifs(state)
    excluded = frozenset(
        device for motif in transmission_gates for device in motif.devices
    )
    motifs = _find_static_placement_motifs(state, excluded=excluded)
    inverter_by_output = {
        motif.output: motif
        for motif in motifs
        if len(motif.inputs) == 1
        and len(motif.p_order) == 1
        and len(motif.n_order) == 1
    }
    plans: dict[str, _NetRoutingRulePlan] = {}
    for motif in motifs:
        if len(motif.inputs) != 1 or len(motif.p_order) != 1 or len(motif.n_order) != 1:
            continue
        input_net = motif.inputs[0]
        try:
            output_pins = _motif_output_pins(state, motif)
            output_paths = _bus_paths(output_pins)
            gate_paths = _bus_paths(_motif_gate_pins(state, motif))
        except ValueError:
            continue
        previous_output = plans.get(motif.output, _NetRoutingRulePlan())
        remote_gate_pins = tuple(
            (terminal, point)
            for terminal, point in route_pin_points(state, motif.output)
            if terminal.endswith(".g")
        )
        diffusion_terminals = {
            terminal
            for terminal, _point in route_pin_points(state, motif.output)
            if terminal.endswith((".d", ".s"))
        }
        local_output_terminals = {terminal for terminal, _point in output_pins}
        if diffusion_terminals != local_output_terminals:
            # A complementary-looking pair embedded in a larger diffusion
            # network is not an inverter macro.  Seeding only that pair would
            # create a disconnected forest and strand the remaining devices.
            continue
        display_text = _rooted_inverter_display_text(
            state,
            motif.output,
            inverter_by_output,
        )
        if display_text is not None and len(remote_gate_pins) >= 2:
            output_center = _pin_center(output_pins, rules.geometry.data_axis)
            plans[motif.output] = _NetRoutingRulePlan(
                wired_terminals=frozenset(terminal for terminal, _point in output_pins),
                labelled_pins=(
                    _PlannedLabel(
                        terminal=f"virtual:{motif.output}",
                        point=output_center,
                        side=PortSide.RIGHT,
                        display_text=display_text,
                    ),
                    *(
                        _PlannedLabel(
                            terminal=terminal,
                            point=point,
                            display_text=display_text,
                        )
                        for terminal, point in remote_gate_pins
                    ),
                ),
                seed_paths=previous_output.seed_paths + output_paths,
            )
        else:
            plans[motif.output] = _NetRoutingRulePlan(
                wired_terminals=previous_output.wired_terminals,
                labelled_pins=previous_output.labelled_pins,
                seed_paths=previous_output.seed_paths + output_paths,
            )
        if state.problem.net(input_net).is_port:
            previous_input = plans.get(input_net, _NetRoutingRulePlan())
            local_input_pins = _motif_gate_pins(state, motif)
            local_input_terminals = {terminal for terminal, _point in local_input_pins}
            remote_input_pins = tuple(
                (terminal, point)
                for terminal, point in route_pin_points(state, input_net)
                if terminal.endswith(".g") and terminal not in local_input_terminals
            )
            unique_input_inverter = (
                sum(
                    candidate.inputs == (input_net,)
                    for candidate in inverter_by_output.values()
                )
                == 1
            )
            if display_text is not None and remote_input_pins and unique_input_inverter:
                input_port = state.port(input_net)
                input_center = _pin_center(
                    local_input_pins,
                    rules.geometry.data_axis,
                )
                plans[input_net] = _NetRoutingRulePlan(
                    wired_terminals=frozenset(
                        (
                            f"port:{input_net}",
                            *(terminal for terminal, _point in local_input_pins),
                        )
                    ),
                    labelled_pins=(
                        _PlannedLabel(
                            terminal=f"port:{input_net}",
                            point=input_port.point,
                            side=input_port.side,
                        ),
                        *(
                            _PlannedLabel(terminal=terminal, point=point)
                            for terminal, point in remote_input_pins
                        ),
                    ),
                    seed_paths=(
                        *previous_input.seed_paths,
                        *gate_paths,
                        _path_through(
                            input_port.point,
                            GridPoint(input_center.x, input_port.point.y),
                            input_center,
                        ),
                    ),
                )
            else:
                plans[input_net] = _NetRoutingRulePlan(
                    wired_terminals=previous_input.wired_terminals,
                    labelled_pins=previous_input.labelled_pins,
                    seed_paths=previous_input.seed_paths + gate_paths,
                )
    return plans


def _rooted_inverter_display_text(
    state: SchematicState,
    net: str,
    inverter_by_output: dict[str, _StaticPlacementMotif],
) -> str | None:
    """Name a buffered external control by root port and inversion parity."""

    current = net
    inverted = False
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        inverter = inverter_by_output.get(current)
        if inverter is None or len(inverter.inputs) != 1:
            break
        current = inverter.inputs[0]
        inverted = not inverted
    if current not in state.problem.ports:
        return None
    if infer_port_side(state.problem, current) != PortSide.LEFT:
        return None
    return f"{current}B" if inverted else current


def _dff_routing_rule_plans(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> dict[str, _NetRoutingRulePlan]:
    """Resolve centered, symmetric, compact routes for a recognized DFF."""

    if (
        not rules.enables(DrawingRuleId.MASTER_SLAVE_LATCH_TOPOLOGY)
        or dict(state.annotations).get("placement_style") != "compound-motifs"
    ):
        return {}
    dff = _master_slave_dff_motif(state)
    if dff is None:
        return {}
    geometry = rules.geometry
    separate_lanes = rules.enables(DrawingRuleId.SEPARATE_DATA_FEEDBACK_LANES)
    plans: dict[str, _NetRoutingRulePlan] = {}

    input_data = next(
        net for net in dff.input_gate.endpoints if net != dff.master.state
    )
    input_tg_data = _tg_endpoint_pins(state, dff.input_gate, input_data)
    input_tg_state = _tg_endpoint_pins(state, dff.input_gate, dff.master.state)
    transfer_master = _tg_endpoint_pins(
        state,
        dff.transfer_gate,
        dff.master.state,
    )
    transfer_slave = _tg_endpoint_pins(
        state,
        dff.transfer_gate,
        dff.slave.state,
    )
    data_port = (f"port:{input_data}", state.port(input_data).point)
    data_track_y = geometry.data_axis - 1
    feedback_track_y = geometry.data_axis
    if separate_lanes:
        input_center = _pin_center(input_tg_data, geometry.data_axis)
        input_paths = (
            *_bus_paths(input_tg_data),
            _path_through(
                data_port[1],
                GridPoint(input_center.x, data_track_y),
            ),
        )
    else:
        input_paths = _connected_bus_paths(
            (data_port,),
            input_tg_data,
            axis=geometry.data_axis,
        )
    plans[input_data] = _NetRoutingRulePlan(
        seed_paths=input_paths,
    )

    for latch, incoming, outgoing in (
        (dff.master, input_tg_state, transfer_master),
        (
            dff.slave,
            transfer_slave,
            ((f"port:{dff.slave.state}", state.port(dff.slave.state).point),),
        ),
    ):
        forward_gate = _motif_gate_pins(state, latch.forward)
        forward_output = _motif_output_pins(state, latch.forward)
        feedback_gate = _motif_gate_pins(state, latch.feedback)
        feedback_output = _motif_output_pins(state, latch.feedback)
        state_paths = list(_bus_paths(incoming))
        state_paths.extend(_bus_paths(forward_gate))
        state_paths.extend(_bus_paths(feedback_output))
        state_paths.extend(_bus_paths(outgoing))
        incoming_center = _pin_center(incoming, geometry.data_axis)
        outgoing_center = _pin_center(outgoing, geometry.data_axis)
        forward_center = _pin_center(forward_gate, geometry.data_axis)
        feedback_center = _pin_center(feedback_output, geometry.data_axis)
        if separate_lanes:
            state_paths.extend(
                (
                    _path_through(
                        GridPoint(incoming_center.x, data_track_y),
                        GridPoint(forward_center.x, data_track_y),
                    ),
                    _path_through(
                        GridPoint(feedback_center.x, data_track_y),
                        GridPoint(outgoing_center.x, data_track_y),
                    ),
                )
            )
        else:
            state_paths.extend(
                (
                    _path_through(incoming_center, forward_center),
                    _path_through(feedback_center, outgoing_center),
                )
            )
        if rules.enables(DrawingRuleId.COMPACT_LATCH_FEEDBACK):
            state_paths.append(
                _path_through(
                    GridPoint(feedback_center.x, feedback_track_y),
                    GridPoint(forward_center.x, feedback_track_y),
                )
            )
        else:
            forward_bottom = max(
                (point for _label, point in forward_gate),
                key=lambda point: point.y,
            )
            feedback_gate_center = _pin_center(feedback_gate, geometry.data_axis)
            escape_direction = 1 if feedback_center.x > feedback_gate_center.x else -1
            escape = GridPoint(
                feedback_center.x + escape_direction,
                feedback_center.y,
            )
            outer_y = geometry.n_row + geometry.rail_clearance + 1
            state_paths.append(
                _path_through(
                    forward_bottom,
                    GridPoint(forward_bottom.x, outer_y),
                    GridPoint(escape.x, outer_y),
                    escape,
                    feedback_center,
                )
            )
        plans[latch.state] = _NetRoutingRulePlan(seed_paths=tuple(state_paths))

        if separate_lanes:
            complement_paths = [
                *_bus_paths(forward_output),
                *_bus_paths(feedback_gate),
                _path_through(
                    GridPoint(
                        forward_output[0][1].x,
                        geometry.data_axis + 1,
                    ),
                    GridPoint(
                        feedback_gate[0][1].x,
                        geometry.data_axis + 1,
                    ),
                ),
            ]
        else:
            complement_paths = [
                *_bus_paths(forward_output),
                *_bus_paths(feedback_gate),
                _path_through(
                    GridPoint(forward_output[0][1].x, geometry.data_axis - 1),
                    GridPoint(feedback_gate[0][1].x, geometry.data_axis - 1),
                ),
            ]
        plans[latch.complement] = _NetRoutingRulePlan(
            seed_paths=tuple(complement_paths)
        )

    clock_input = dff.clock_inverter.inputs[0]
    clock_output = dff.clock_inverter.output
    clock_gate = _motif_gate_pins(state, dff.clock_inverter)
    clock_driver = _motif_output_pins(state, dff.clock_inverter)
    input_clock_pin = _gate_pin_for_net(
        state,
        dff.input_gate,
        clock_input,
    )
    input_complement_pin = _gate_pin_for_net(
        state,
        dff.input_gate,
        clock_output,
    )
    transfer_clock_pin = _gate_pin_for_net(
        state,
        dff.transfer_gate,
        clock_input,
    )
    transfer_complement_pin = _gate_pin_for_net(
        state,
        dff.transfer_gate,
        clock_output,
    )
    clock_port = (f"port:{clock_input}", state.port(clock_input).point)
    clock_center = _pin_center(clock_gate, geometry.data_axis)
    clock_paths = [
        *_bus_paths(clock_gate),
        _path_through(clock_port[1], clock_center),
    ]
    plans[clock_input] = _NetRoutingRulePlan(
        wired_terminals=frozenset(
            (
                clock_port[0],
                *(label for label, _point in clock_gate),
            )
        ),
        labelled_pins=(
            _PlannedLabel(
                terminal=clock_port[0],
                point=clock_port[1],
                side=state.port(clock_input).side,
            ),
            _PlannedLabel(
                terminal=input_clock_pin[0],
                point=input_clock_pin[1],
            ),
            _PlannedLabel(
                terminal=transfer_clock_pin[0],
                point=transfer_clock_pin[1],
            ),
        ),
        seed_paths=tuple(clock_paths),
    )
    clock_center = _pin_center(clock_driver, geometry.data_axis)
    plans[clock_output] = _NetRoutingRulePlan(
        wired_terminals=frozenset(label for label, _point in clock_driver),
        labelled_pins=(
            _PlannedLabel(
                terminal=f"virtual:{clock_output}",
                point=clock_center,
                side=PortSide.RIGHT,
            ),
            _PlannedLabel(
                terminal=input_complement_pin[0],
                point=input_complement_pin[1],
            ),
            _PlannedLabel(
                terminal=transfer_complement_pin[0],
                point=transfer_complement_pin[1],
            ),
        ),
        seed_paths=_bus_paths(clock_driver),
    )
    return plans


def _tg_mux_routing_rule_plans(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> dict[str, _NetRoutingRulePlan]:
    """Build compact local routes and checked labels for a TG-mux bank."""

    if (
        not rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY)
        or dict(state.annotations).get("placement_template") != "tg-mux-bank"
    ):
        return {}
    bank = _tg_mux_bank_motif(state)
    if bank is None:
        return {}

    plans: dict[str, _NetRoutingRulePlan] = {}
    source_by_output = {source.output: source for source in bank.data_sources}
    source_chains = _tg_mux_source_chains(bank)
    if source_chains is None:
        return {}
    for chain in source_chains:
        for producer, consumer in itertools.pairwise(chain):
            intermediate_net = producer.output
            output_pins = _motif_output_pins(state, producer)
            input_pins = _motif_input_pins(state, consumer, intermediate_net)
            if not output_pins or not input_pins:
                continue
            try:
                output_paths, output_anchor, _terminal = _local_output_tree(output_pins)
                input_paths = _bus_paths(input_pins)
                input_center = _pin_center(input_pins, rules.geometry.data_axis)
            except ValueError:
                continue
            connector: tuple[WirePath, ...] = ()
            if output_anchor != input_center:
                connector = (
                    _path_through(
                        output_anchor,
                        GridPoint(input_center.x, output_anchor.y),
                        input_center,
                    ),
                )
            plans[intermediate_net] = _NetRoutingRulePlan(
                seed_paths=(*output_paths, *input_paths, *connector)
            )
    if rules.enables(DrawingRuleId.MUX_SOURCE_INPUT_LABELS):
        source_inputs = tuple(
            net
            for net in state.problem.ports
            if any(net in source.inputs for source in bank.data_sources)
        )
        source_devices = frozenset(
            device for source in bank.data_sources for device in source.devices
        )
        for input_net in source_inputs:
            gate_pins = tuple(
                _primitive_pin(state, primitive, "g")
                for primitive in state.problem.primitives
                if primitive.name in source_devices
                and primitive.net_for("g") == input_net
            )
            plans[input_net] = _NetRoutingRulePlan(
                wired_terminals=frozenset(),
                labelled_pins=(
                    _PlannedLabel(
                        terminal=f"port:{input_net}",
                        point=state.port(input_net).point,
                        side=PortSide.LEFT,
                    ),
                    *(
                        _PlannedLabel(
                            terminal=terminal,
                            point=point,
                            side=PortSide.LEFT,
                        )
                        for terminal, point in gate_pins
                    ),
                ),
            )
    if rules.enables(DrawingRuleId.SHARED_MUX_DATA_LABELS):
        for data_net in bank.lanes[0].data_key:
            seed_paths: list[WirePath] = []
            labelled_pins: list[_PlannedLabel] = []
            wired_terminals: set[str] = set()
            source = source_by_output.get(data_net)
            if source is not None:
                source_pins = _motif_output_pins(state, source)
                source_paths, source_anchor, source_terminal = _local_output_tree(
                    source_pins
                )
                seed_paths.extend(source_paths)
                labelled_pins.append(
                    _PlannedLabel(
                        terminal=source_terminal,
                        point=source_anchor,
                        side=PortSide.RIGHT,
                    )
                )
                wired_terminals.update(label for label, _point in source_pins)
            elif state.problem.net(data_net).is_port:
                labelled_pins.append(
                    _PlannedLabel(
                        terminal=f"port:{data_net}",
                        point=state.port(data_net).point,
                        side=state.port(data_net).side,
                    )
                )

            for lane in bank.lanes:
                gate = (
                    lane.low_gate if data_net == lane.data_when_low else lane.high_gate
                )
                endpoint_pins = _tg_endpoint_pins(state, gate, data_net)
                seed_paths.extend(_bus_paths(endpoint_pins))
                labelled_pins.append(
                    _PlannedLabel(
                        terminal=f"virtual:{data_net}:{lane.output}",
                        point=_pin_center(
                            endpoint_pins,
                            rules.geometry.data_axis,
                        ),
                        side=PortSide.LEFT,
                    )
                )
                wired_terminals.update(label for label, _point in endpoint_pins)
            plans[data_net] = _NetRoutingRulePlan(
                wired_terminals=frozenset(wired_terminals),
                labelled_pins=tuple(labelled_pins),
                seed_paths=tuple(seed_paths),
            )

    for lane in bank.lanes:
        select_gate = _motif_gate_pins(state, lane.select_inverter)
        select_driver = _motif_output_pins(state, lane.select_inverter)
        select_port = (f"port:{lane.select}", state.port(lane.select).point)
        high_select_pin = _gate_pin_for_net(state, lane.high_gate, lane.select)
        low_select_pin = _gate_pin_for_net(state, lane.low_gate, lane.select)
        select_center = _pin_center(select_gate, rules.geometry.data_axis)
        plans[lane.select] = _NetRoutingRulePlan(
            wired_terminals=frozenset(
                (select_port[0], *(label for label, _point in select_gate))
            ),
            labelled_pins=(
                _PlannedLabel(
                    terminal=select_port[0],
                    point=select_port[1],
                    side=PortSide.LEFT,
                ),
                _PlannedLabel(
                    terminal=high_select_pin[0],
                    point=high_select_pin[1],
                ),
                _PlannedLabel(
                    terminal=low_select_pin[0],
                    point=low_select_pin[1],
                ),
            ),
            seed_paths=(
                *_bus_paths(select_gate),
                _path_through(select_port[1], select_center),
            ),
        )

        high_select_bar_pin = _gate_pin_for_net(
            state,
            lane.high_gate,
            lane.select_bar,
        )
        low_select_bar_pin = _gate_pin_for_net(
            state,
            lane.low_gate,
            lane.select_bar,
        )
        select_bar_center = _pin_center(select_driver, rules.geometry.data_axis)
        plans[lane.select_bar] = _NetRoutingRulePlan(
            wired_terminals=frozenset(label for label, _point in select_driver),
            labelled_pins=(
                _PlannedLabel(
                    terminal=f"virtual:{lane.select_bar}",
                    point=select_bar_center,
                    side=PortSide.RIGHT,
                ),
                _PlannedLabel(
                    terminal=high_select_bar_pin[0],
                    point=high_select_bar_pin[1],
                ),
                _PlannedLabel(
                    terminal=low_select_bar_pin[0],
                    point=low_select_bar_pin[1],
                ),
            ),
            seed_paths=_bus_paths(select_driver),
        )

        high_output = _tg_endpoint_pins(
            state,
            lane.high_gate,
            lane.mux_output,
        )
        low_output = _tg_endpoint_pins(
            state,
            lane.low_gate,
            lane.mux_output,
        )
        output_gate = _motif_gate_pins(state, lane.output_inverter)
        high_center = _pin_center(high_output, rules.geometry.data_axis)
        low_center = _pin_center(low_output, rules.geometry.data_axis)
        gate_center = _pin_center(output_gate, rules.geometry.data_axis)
        spine_center = GridPoint(high_center.x, gate_center.y)
        plans[lane.mux_output] = _NetRoutingRulePlan(
            seed_paths=(
                *_bus_paths(high_output),
                *_bus_paths(low_output),
                *_bus_paths(output_gate),
                _path_through(high_center, low_center),
                _path_through(spine_center, gate_center),
            )
        )

        output_pins = _motif_output_pins(state, lane.output_inverter)
        output_center = _pin_center(output_pins, rules.geometry.data_axis)
        output_port = (f"port:{lane.output}", state.port(lane.output).point)
        plans[lane.output] = _NetRoutingRulePlan(
            seed_paths=(
                *_bus_paths(output_pins),
                _path_through(output_center, output_port[1]),
            )
        )
    return plans


def _tg_mux_tree_routing_rule_plans(
    state: SchematicState,
    rules: DrawingRuleSet,
) -> dict[str, _NetRoutingRulePlan]:
    """Route a pass-gate mux as a physical data tree with labelled controls."""

    if (
        not rules.enables(DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY)
        or dict(state.annotations).get("placement_template") != "tg-mux-tree"
    ):
        return {}
    tree = _tg_mux_tree_motif(state)
    if tree is None:
        return {}

    plans: dict[str, _NetRoutingRulePlan] = {}
    source_by_output = {source.output: source for source in tree.data_sources}
    graph: nx.Graph[str] = nx.Graph()
    gates_by_net: dict[str, list[_TransmissionGatePlacementMotif]] = defaultdict(list)
    for gate in tree.pass_gates:
        graph.add_edge(*gate.endpoints)
        for net in gate.endpoints:
            gates_by_net[net].append(gate)

    # Diffusion connectivity remains physical.  Every tree vertex is drawn as
    # one local complementary bus; branch vertices share a vertical spine and
    # advance horizontally toward the root.  This exposes the actual mux tree
    # instead of asking a terminal-by-terminal maze router to rediscover it.
    for net in graph.nodes:
        groups: list[tuple[tuple[str, GridPoint], ...]] = []
        source = source_by_output.get(net)
        if source is not None:
            groups.append(_motif_output_pins(state, source))
        groups.extend(_tg_endpoint_pins(state, gate, net) for gate in gates_by_net[net])
        if net == tree.root_net:
            groups.append(_motif_gate_pins(state, tree.output_inverter))
        nonempty_groups = tuple(group for group in groups if group)
        if not nonempty_groups:
            continue
        seed_paths = [path for group in nonempty_groups for path in _bus_paths(group)]
        centers = tuple(
            _pin_center(group, rules.geometry.data_axis) for group in nonempty_groups
        )
        seed_paths.extend(_mux_tree_center_paths(centers))
        plans[net] = _NetRoutingRulePlan(seed_paths=tuple(seed_paths))

    for source in tree.data_sources:
        for input_net in source.inputs:
            if input_net not in state.problem.ports:
                continue
            input_pins = _motif_input_pins(state, source, input_net)
            if not input_pins:
                continue
            input_center = _pin_center(input_pins, rules.geometry.data_axis)
            input_port = state.port(input_net)
            plans[input_net] = _NetRoutingRulePlan(
                seed_paths=(
                    *_bus_paths(input_pins),
                    _path_through(
                        input_port.point,
                        GridPoint(input_center.x, input_port.point.y),
                        input_center,
                    ),
                )
            )

    output_pins = _motif_output_pins(state, tree.output_inverter)
    output_port = state.port(tree.output_inverter.output)
    output_center = _pin_center(output_pins, rules.geometry.data_axis)
    plans[tree.output_inverter.output] = _NetRoutingRulePlan(
        seed_paths=(
            *_bus_paths(output_pins),
            _path_through(output_center, output_port.point),
        )
    )

    # Select nets are global controls, not data.  Draw their local inverter
    # connection once and use checked same-name labels at remote TG gates.  It
    # removes tall control trunks without hiding any diffusion connectivity.
    for control in tree.control_inverters:
        select = control.inputs[0]
        select_bar = control.output
        select_gate = _motif_gate_pins(state, control)
        select_driver = _motif_output_pins(state, control)
        select_port = state.port(select)
        select_remote = tuple(
            _gate_pin_for_net(state, gate, select)
            for gate in tree.pass_gates
            if select in {gate.pmos.net_for("g"), gate.nmos.net_for("g")}
        )
        select_bar_remote = tuple(
            _gate_pin_for_net(state, gate, select_bar)
            for gate in tree.pass_gates
            if select_bar in {gate.pmos.net_for("g"), gate.nmos.net_for("g")}
        )
        select_center = _pin_center(select_gate, rules.geometry.data_axis)
        plans[select] = _NetRoutingRulePlan(
            wired_terminals=frozenset(
                (f"port:{select}", *(terminal for terminal, _point in select_gate))
            ),
            labelled_pins=(
                _PlannedLabel(
                    terminal=f"port:{select}",
                    point=select_port.point,
                    side=select_port.side,
                ),
                *(
                    _PlannedLabel(terminal=terminal, point=point)
                    for terminal, point in select_remote
                ),
            ),
            seed_paths=(
                *_bus_paths(select_gate),
                _path_through(
                    select_port.point,
                    GridPoint(select_center.x, select_port.point.y),
                    select_center,
                ),
            ),
        )
        select_bar_center = _pin_center(select_driver, rules.geometry.data_axis)
        select_bar_display = f"{select}B"
        plans[select_bar] = _NetRoutingRulePlan(
            wired_terminals=frozenset(terminal for terminal, _point in select_driver),
            labelled_pins=(
                _PlannedLabel(
                    terminal=f"virtual:{select_bar}",
                    point=select_bar_center,
                    side=PortSide.RIGHT,
                    display_text=select_bar_display,
                ),
                *(
                    _PlannedLabel(
                        terminal=terminal,
                        point=point,
                        display_text=select_bar_display,
                    )
                    for terminal, point in select_bar_remote
                ),
            ),
            seed_paths=_bus_paths(select_driver),
        )
    return plans


def _mux_tree_center_paths(
    centers: tuple[GridPoint, ...],
) -> tuple[WirePath, ...]:
    """Join local mux endpoint buses with a monotone branch toward the root."""

    unique = tuple(dict.fromkeys(centers))
    if len(unique) < 2:
        return ()
    if len({point.y for point in unique}) == 1:
        ordered = sorted(unique, key=lambda point: point.x)
        return tuple(
            _path_through(left, right)
            for left, right in itertools.pairwise(ordered)
            if left != right
        )

    parent = max(unique, key=lambda point: (point.x, -point.y))
    children = tuple(point for point in unique if point != parent)
    spine_x = max(point.x for point in children)
    minimum_y = min(point.y for point in children)
    maximum_y = max(point.y for point in children)
    paths: list[WirePath] = []
    if minimum_y != maximum_y:
        paths.append(
            _path_through(
                GridPoint(spine_x, minimum_y),
                GridPoint(spine_x, maximum_y),
            )
        )
    for child in children:
        spine_point = GridPoint(spine_x, child.y)
        if child != spine_point:
            paths.append(_path_through(child, spine_point))
    branch = GridPoint(spine_x, parent.y)
    if branch != parent:
        paths.append(_path_through(branch, parent))
    return tuple(paths)


def _local_output_tree(
    pins: tuple[tuple[str, GridPoint], ...],
) -> tuple[tuple[WirePath, ...], GridPoint, str]:
    """Connect a static-gate output locally and return a label anchor."""

    if not pins:
        raise ValueError("local output tree requires at least one pin")
    anchor = max(
        (point for _label, point in pins),
        key=lambda point: (point.x, -point.y),
    )
    anchor_terminal = next(label for label, point in pins if point == anchor)
    paths: list[WirePath] = []
    for _label, point in pins:
        if point == anchor:
            continue
        elbow = GridPoint(anchor.x, point.y)
        paths.append(_path_through(point, elbow, anchor))
    return tuple(paths), anchor, anchor_terminal


def _motif_gate_pins(
    state: SchematicState,
    motif: _StaticPlacementMotif,
) -> tuple[tuple[str, GridPoint], ...]:
    """Return the complementary gate anchors of an inverter motif."""

    return tuple(
        _primitive_pin(state, primitive, "g")
        for primitive, _top_net in (*motif.p_order, *motif.n_order)
    )


def _motif_input_pins(
    state: SchematicState,
    motif: _StaticPlacementMotif,
    net: str,
) -> tuple[tuple[str, GridPoint], ...]:
    """Return gate anchors in one static motif controlled by ``net``."""

    return tuple(
        _primitive_pin(state, primitive, "g")
        for primitive, _top_net in (*motif.p_order, *motif.n_order)
        if primitive.net_for("g") == net
    )


def _motif_output_pins(
    state: SchematicState,
    motif: _StaticPlacementMotif,
) -> tuple[tuple[str, GridPoint], ...]:
    """Return diffusion pins tied to a static motif output."""

    pins: list[tuple[str, GridPoint]] = []
    for primitive, _top_net in (*motif.p_order, *motif.n_order):
        terminal = next(
            (
                terminal
                for terminal in ("d", "s")
                if primitive.net_for(terminal) == motif.output
            ),
            None,
        )
        if terminal is not None:
            pins.append(_primitive_pin(state, primitive, terminal))
    return tuple(pins)


def _tg_endpoint_pins(
    state: SchematicState,
    motif: _TransmissionGatePlacementMotif,
    net: str,
) -> tuple[tuple[str, GridPoint], ...]:
    """Return both diffusion pins on one transmission-gate endpoint."""

    pins: list[tuple[str, GridPoint]] = []
    for primitive in (motif.pmos, motif.nmos):
        terminal = next(
            terminal for terminal in ("d", "s") if primitive.net_for(terminal) == net
        )
        pins.append(_primitive_pin(state, primitive, terminal))
    return tuple(pins)


def _gate_pin_for_net(
    state: SchematicState,
    motif: _TransmissionGatePlacementMotif,
    net: str,
) -> tuple[str, GridPoint]:
    """Return the TG gate pin controlled by ``net``."""

    primitive = next(
        primitive
        for primitive in (motif.pmos, motif.nmos)
        if primitive.net_for("g") == net
    )
    return _primitive_pin(state, primitive, "g")


def _primitive_pin(
    state: SchematicState,
    primitive: Primitive,
    terminal: str,
) -> tuple[str, GridPoint]:
    """Return one stable terminal identifier and its placed grid point."""

    return (
        f"{primitive.name}.{terminal}",
        terminal_point(primitive, state.placement(primitive.name), terminal),
    )


def _pin_center(
    pins: tuple[tuple[str, GridPoint], ...],
    preferred_axis: int,
) -> GridPoint:
    """Return the exact midpoint of an aligned complementary pin pair."""

    points = tuple(point for _label, point in pins)
    if len(points) == 1:
        return points[0]
    if len({point.x for point in points}) == 1:
        midpoint_y = round(sum(point.y for point in points) / len(points))
        return GridPoint(points[0].x, midpoint_y)
    if len({point.y for point in points}) == 1:
        return GridPoint(
            round(sum(point.x for point in points) / len(points)),
            points[0].y,
        )
    raise ValueError(f"pins are not aligned: {points}")


def _bus_paths(
    pins: tuple[tuple[str, GridPoint], ...],
) -> tuple[WirePath, ...]:
    """Return one straight bus joining an aligned set of pins."""

    points = tuple(dict.fromkeys(point for _label, point in pins))
    if len(points) < 2:
        return ()
    if len({point.x for point in points}) == 1:
        ordered = sorted(points, key=lambda point: point.y)
    elif len({point.y for point in points}) == 1:
        ordered = sorted(points, key=lambda point: point.x)
    else:
        raise ValueError(f"pins are not aligned: {points}")
    return (WirePath(points=(ordered[0], ordered[-1])),)


def _connected_bus_paths(
    left: tuple[tuple[str, GridPoint], ...],
    right: tuple[tuple[str, GridPoint], ...],
    *,
    axis: int,
) -> tuple[WirePath, ...]:
    """Join two aligned buses at a shared horizontal data axis."""

    return (
        *_bus_paths(left),
        *_bus_paths(right),
        _path_through(_pin_center(left, axis), _pin_center(right, axis)),
    )


def _path_through(*points: GridPoint) -> WirePath:
    """Build an orthogonal path while removing consecutive duplicate points."""

    unique: list[GridPoint] = []
    for point in points:
        if not unique or unique[-1] != point:
            unique.append(point)
    if len(unique) < 2:
        raise ValueError("guided path requires at least two distinct points")
    return WirePath(points=tuple(unique))


def _ordered_unique_pins(
    state: SchematicState, net: str
) -> tuple[tuple[str, GridPoint], ...]:
    pins = list(route_pin_points(state, net))
    pins.sort(key=lambda item: (not item[0].startswith("port:"), item[0]))
    seen: set[GridPoint] = set()
    unique: list[tuple[str, GridPoint]] = []
    for label, point in pins:
        if point in seen:
            continue
        seen.add(point)
        unique.append((label, point))
    return tuple(unique)


def _presentation_pins(
    state: SchematicState,
    net: str,
    *,
    hide_bulk: bool,
    allow_bulk_only_well: bool = False,
) -> tuple[tuple[tuple[str, GridPoint], ...], tuple[str, ...]]:
    """Separate visible route anchors from implicit bulk connections."""

    raw = tuple(sorted(route_pin_points(state, net), key=lambda item: item[0]))
    hidden = (
        {
            terminal
            for terminal, _point in raw
            if can_hide_bulk_terminal(state.problem, terminal, net)
        }
        if hide_bulk
        and can_hide_bulk_net(
            state.problem,
            net,
            allow_bulk_only_well=allow_bulk_only_well,
        )
        else set()
    )
    visible = [(terminal, point) for terminal, point in raw if terminal not in hidden]

    device_terminals = [
        terminal for terminal, _point in visible if not terminal.startswith("port:")
    ]
    if not device_terminals:
        hidden.update(
            terminal for terminal, _point in visible if terminal.startswith("port:")
        )
        visible = [
            (terminal, point) for terminal, point in visible if terminal not in hidden
        ]

    seen: set[GridPoint] = set()
    unique: list[tuple[str, GridPoint]] = []
    for terminal, point in sorted(
        visible,
        key=lambda item: (not item[0].startswith("port:"), item[0]),
    ):
        if point in seen:
            continue
        seen.add(point)
        unique.append((terminal, point))
    return tuple(unique), tuple(sorted(hidden))


def _prefer_net_labels(
    state: SchematicState,
    net: str,
    pins: tuple[tuple[str, GridPoint], ...],
) -> bool:
    """Use local labels only for compact or complementary control nets."""

    device_terminals = [
        terminal for terminal, _point in pins if not terminal.startswith("port:")
    ]
    return bool(device_terminals) and prefers_local_labels(state.problem, net)


def _hybrid_gate_label_pins(
    state: SchematicState,
    net: str,
    pins: tuple[tuple[str, GridPoint], ...],
) -> (
    tuple[
        tuple[tuple[str, GridPoint], ...],
        tuple[tuple[str, GridPoint], ...],
    ]
    | None
):
    """Wire a local gate pair and label only geometrically remote gate sinks."""

    if not supports_hybrid_gate_labels(state.problem, net):
        return None
    port_pin = next(
        (item for item in pins if item[0].startswith("port:")),
        None,
    )
    device_pins = tuple(item for item in pins if not item[0].startswith("port:"))
    if port_pin is None or len(device_pins) < 2:
        return None
    device_points = tuple(point for _terminal, point in device_pins)
    if (
        len({point.x for point in device_points}) == 1
        or len({point.y for point in device_points}) == 1
    ):
        return None
    primary = min(
        device_pins,
        key=lambda item: (port_pin[1].manhattan_distance(item[1]), item[0]),
    )
    remote = tuple(item for item in device_pins if item != primary)
    return (port_pin, primary), (port_pin, *remote)


def _label_side(
    state: SchematicState,
    terminal: str,
    point: GridPoint,
) -> PortSide:
    """Point a local label away from its attached port or device symbol."""

    if terminal.startswith("port:"):
        return state.port(terminal.removeprefix("port:")).side
    if terminal.startswith("virtual:"):
        return PortSide.RIGHT
    device_name, _separator, _pin = terminal.rpartition(".")
    center = state.placement(device_name).center
    delta_x = point.x - center.x
    delta_y = point.y - center.y
    if abs(delta_x) >= abs(delta_y):
        return PortSide.LEFT if delta_x < 0 else PortSide.RIGHT
    return PortSide.TOP if delta_y < 0 else PortSide.BOTTOM


def _manhattan_path(
    start: GridPoint, goal: GridPoint, *, horizontal_first: bool
) -> WirePath:
    if start == goal:
        return WirePath(points=(start,))
    if start.x == goal.x or start.y == goal.y:
        return WirePath(points=(start, goal))
    elbow = (
        GridPoint(goal.x, start.y) if horizontal_first else GridPoint(start.x, goal.y)
    )
    return WirePath(points=(start, elbow, goal))


def _rail_route(
    state: SchematicState,
    net: str,
    pins: tuple[tuple[str, GridPoint], ...],
) -> NetRoute:
    port_point = next(
        (point for label, point in pins if label.startswith("port:")),
        pins[0][1],
    )
    rail_y = port_point.y
    min_x = min(point.x for _label, point in pins)
    max_x = max(point.x for _label, point in pins)
    paths: list[WirePath] = []
    if min_x != max_x:
        paths.append(
            WirePath(points=(GridPoint(min_x, rail_y), GridPoint(max_x, rail_y)))
        )
    for _label, point in pins:
        projection = GridPoint(point.x, rail_y)
        if point != projection:
            paths.append(WirePath(points=(point, projection)))
    return NetRoute(
        net=net,
        paths=tuple(paths),
        junctions=_route_junctions(tuple(paths)),
    )


def _routing_bounds(state: SchematicState, *, padding: int) -> GridBounds:
    points = [placement.center for placement in state.placements]
    points.extend(port.point for port in state.ports)
    return GridBounds(
        min(point.x for point in points) - padding,
        min(point.y for point in points) - padding,
        max(point.x for point in points) + padding,
        max(point.y for point in points) + padding,
    )


def _expand_bounds(bounds: GridBounds, amount: int) -> GridBounds:
    return GridBounds(
        bounds.min_x - amount,
        bounds.min_y - amount,
        bounds.max_x + amount,
        bounds.max_y + amount,
    )


type _SearchKey = tuple[GridPoint, str]


def _astar_path(
    *,
    start: GridPoint,
    goals: set[GridPoint],
    bounds: GridBounds,
    blocked: set[GridPoint],
    net: str,
    edge_owner: dict[tuple[GridPoint, GridPoint], str],
    point_owners: dict[GridPoint, set[str]],
    terminal_owners: dict[GridPoint, set[str]],
    bend_penalty: float,
    crossing_penalty: float,
    crossing_policy: CrossingPolicy,
    preferred_corridor_y: int | None = None,
) -> tuple[GridPoint, ...] | None:
    if start in goals:
        return (start,)
    directions = ((1, 0, "h"), (-1, 0, "h"), (0, 1, "v"), (0, -1, "v"))
    serial = itertools.count()
    start_key: _SearchKey = (start, "")
    queue: list[tuple[float, float, int, _SearchKey]] = [
        (_distance_to_set(start, goals), 0.0, next(serial), start_key)
    ]
    parent: dict[_SearchKey, _SearchKey] = {}
    best_cost: dict[_SearchKey, float] = {start_key: 0.0}
    found: _SearchKey | None = None
    straight_route_axes = _straight_route_axes(edge_owner)

    while queue:
        _estimate, cost, _serial, key = heapq.heappop(queue)
        point, previous_direction = key
        if cost != best_cost.get(key):
            continue
        foreign_at_point = point_owners.get(point, set()) - {net}
        # A branch may not terminate on a different-net crossing: doing so
        # turns a visual crossover into an ambiguous electrical junction.
        if point in goals and not foreign_at_point:
            found = key
            break
        for dx, dy, direction in directions:
            # Once the search enters a legal crossover it must leave in the
            # same direction; a turn at the crossing is always ambiguous.
            if (
                foreign_at_point
                and previous_direction
                and direction != previous_direction
            ):
                continue
            neighbor = GridPoint(point.x + dx, point.y + dy)
            if not bounds.contains(neighbor):
                continue
            if neighbor in blocked and neighbor not in goals:
                continue
            if terminal_owners.get(neighbor, set()) - {net}:
                continue
            edge = (point, neighbor) if point <= neighbor else (neighbor, point)
            owner = edge_owner.get(edge)
            if owner is not None and owner != net:
                continue
            step = 1.0
            if previous_direction and previous_direction != direction:
                step += bend_penalty
            if preferred_corridor_y is not None and direction == "h":
                # A visual program may reserve an outer horizontal lane for a
                # feedback relation.  This is a soft guide: terminal escape
                # and obstacle legality still dominate, while long horizontal
                # trunks are pulled toward the declared semantic corridor.
                step += min(4.0, 0.2 * abs(neighbor.y - preferred_corridor_y))
            other_point_nets = point_owners.get(neighbor, set()) - {net}
            if other_point_nets:
                if crossing_policy == CrossingPolicy.FORBID:
                    continue
                if len(other_point_nets) != 1:
                    continue
                foreign_axis = straight_route_axes.get(
                    (neighbor, next(iter(other_point_nets)))
                )
                if foreign_axis is None or foreign_axis == direction:
                    continue
                step += crossing_penalty * len(other_point_nets)
            next_cost = cost + step
            next_key: _SearchKey = (neighbor, direction)
            if next_cost >= best_cost.get(next_key, math.inf):
                continue
            best_cost[next_key] = next_cost
            parent[next_key] = key
            estimate = next_cost + _distance_to_set(neighbor, goals)
            heapq.heappush(queue, (estimate, next_cost, next(serial), next_key))

    if found is None:
        return None
    points: list[GridPoint] = [found[0]]
    current = found
    while current != start_key:
        current = parent[current]
        points.append(current[0])
    points.reverse()
    return tuple(points)


def _straight_route_axes(
    edge_owner: dict[tuple[GridPoint, GridPoint], str],
) -> dict[tuple[GridPoint, str], str]:
    """Index points where an existing net passes straight horizontally/vertically."""

    neighbors: dict[tuple[GridPoint, str], set[GridPoint]] = defaultdict(set)
    for (left, right), edge_net in edge_owner.items():
        neighbors[(left, edge_net)].add(right)
        neighbors[(right, edge_net)].add(left)
    axes: dict[tuple[GridPoint, str], str] = {}
    for key, adjacent in neighbors.items():
        if len(adjacent) != 2:
            continue
        point, _owner = key
        first, second = tuple(adjacent)
        if first.y == point.y == second.y:
            axes[key] = "h"
        elif first.x == point.x == second.x:
            axes[key] = "v"
    return axes


def _distance_to_set(point: GridPoint, goals: set[GridPoint]) -> int:
    return min(point.manhattan_distance(goal) for goal in goals)


def _signal_order_key(
    state: SchematicState,
    net: DrawingNet,
    order: str,
) -> tuple[int, int, int, str]:
    """Return a deterministic priority key for one signal net."""

    net_name = net.name
    fanout = len(route_pin_points(state, net_name))
    port = next((item for item in state.ports if item.net == net_name), None)
    has_port = port is not None
    right_output = port is not None and port.side == PortSide.RIGHT
    if order == "ports-first":
        return (0 if has_port else 1, 0, -fanout, net_name)
    if order == "outputs-first":
        return (0 if right_output else 1, 0 if has_port else 1, -fanout, net_name)
    if order == "local-first":
        points = tuple(point for _terminal, point in route_pin_points(state, net_name))
        span = (
            max(point.x for point in points)
            - min(point.x for point in points)
            + max(point.y for point in points)
            - min(point.y for point in points)
            if points
            else 0
        )
        return (0 if fanout <= 2 else 1, span, fanout, net_name)
    if order == "reverse":
        return (0, 0 if has_port else 1, fanout, net_name[::-1])
    if order != "fanout":
        raise ValueError(f"unknown signal order {order!r}")
    return (0, 0 if has_port else 1, -fanout, net_name)


def _claim_route(
    route: NetRoute,
    edge_owner: dict[tuple[GridPoint, GridPoint], str],
    point_owners: dict[GridPoint, set[str]],
) -> None:
    for path in route.paths:
        _claim_path(path, route.net, edge_owner, point_owners)


def _emit_routing_progress(
    state: SchematicState,
    completed: dict[str, NetRoute],
    *,
    iteration: int,
    algorithm: str,
    context: StageContext,
) -> None:
    """Publish the current routed/labelled net prefix to stage observers."""

    partial = replace(
        state,
        stage=DrawingStage.ROUTE,
        algorithm=algorithm,
        routes=tuple(
            completed[item.name]
            for item in state.problem.nets
            if item.name in completed
        ),
    )
    context.emit(
        stage=DrawingStage.ROUTE,
        algorithm=algorithm,
        iteration=iteration,
        state=partial,
    )


def _claim_path(
    path: WirePath,
    net: str,
    edge_owner: dict[tuple[GridPoint, GridPoint], str],
    point_owners: dict[GridPoint, set[str]],
) -> None:
    for edge in expand_path(path):
        edge_owner.setdefault(edge, net)
        point_owners[edge[0]].add(net)
        point_owners[edge[1]].add(net)


def _route_junctions(paths: tuple[WirePath, ...]) -> tuple[GridPoint, ...]:
    neighbors: dict[GridPoint, set[GridPoint]] = defaultdict(set)
    for path in paths:
        try:
            edges = expand_path(path)
        except ValueError:
            continue
        for left, right in edges:
            neighbors[left].add(right)
            neighbors[right].add(left)
    return tuple(
        sorted(point for point, adjacent in neighbors.items() if len(adjacent) > 2)
    )


def _canonical_tree_paths(paths: tuple[WirePath, ...]) -> tuple[WirePath, ...]:
    edges: set[tuple[GridPoint, GridPoint]] = set()
    for path in paths:
        try:
            edges.update(expand_path(path))
        except ValueError:
            continue
    graph: nx.Graph[GridPoint] = nx.Graph()
    graph.add_edges_from(sorted(edges))
    forest = nx.minimum_spanning_tree(graph)
    tree_edges = {
        (left, right) if left <= right else (right, left)
        for left, right in forest.edges
    }
    return _paths_from_edges(tree_edges)


def _paths_from_edges(
    edges: set[tuple[GridPoint, GridPoint]],
) -> tuple[WirePath, ...]:
    neighbors: dict[GridPoint, set[GridPoint]] = defaultdict(set)
    for left, right in edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    visited: set[tuple[GridPoint, GridPoint]] = set()
    output: list[WirePath] = []
    starts = sorted(
        point for point, adjacent in neighbors.items() if len(adjacent) != 2
    )
    for start in starts:
        for neighbor in sorted(neighbors[start]):
            first_edge = (start, neighbor) if start <= neighbor else (neighbor, start)
            if first_edge in visited:
                continue
            points = [start, neighbor]
            visited.add(first_edge)
            previous = start
            current = neighbor
            while len(neighbors[current]) == 2:
                following = next(
                    item for item in sorted(neighbors[current]) if item != previous
                )
                edge = (
                    (current, following)
                    if current <= following
                    else (following, current)
                )
                if edge in visited:
                    break
                visited.add(edge)
                points.append(following)
                previous, current = current, following
            simplified = simplify_path(WirePath(points=tuple(points)))
            canonical = min(simplified.points, tuple(reversed(simplified.points)))
            output.append(WirePath(points=canonical))
    output.sort(key=lambda path: path.points)
    return tuple(output)

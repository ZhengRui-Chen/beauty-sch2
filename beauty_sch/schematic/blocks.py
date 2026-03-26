"""Schematic block data models.

This module defines typed, immutable containers for recognized circuit blocks.
They are intentionally lightweight so block extraction and rendering code can
share a stable contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

from beauty_sch.cdl.connectivity import NetRole
from beauty_sch.schematic.rules import (
    EdgePat,
    LeafPat,
    NodeConstraint,
    ParPat,
    Rule,
    RuleMatch,
    SerPat,
    Var,
    find_rule_matches,
)
from beauty_sch.schematic.switchgraph import SwitchGraph


def _require_non_empty(value: str, field_name: str) -> None:
    if not value:
        raise ValueError(f"{field_name} must be non-empty")


@dataclass(frozen=True, slots=True)
class BlockPin:
    """A named external pin on a recognized block."""

    name: str
    net: str
    side_hint: str | None = None
    order_hint: int = 0

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "BlockPin.name")
        _require_non_empty(self.net, "BlockPin.net")


@dataclass(frozen=True, slots=True)
class BlockCandidate:
    """A scored candidate block before final conflict resolution."""

    candidate_id: str
    block_type: str
    devices: tuple[str, ...]
    pins: tuple[BlockPin, ...]
    score: float = 0.0
    template_name: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.candidate_id, "BlockCandidate.candidate_id")
        _require_non_empty(self.block_type, "BlockCandidate.block_type")


@dataclass(frozen=True, slots=True)
class Block:
    """A finalized block selected for downstream drawing."""

    block_id: str
    block_type: str
    devices: tuple[str, ...]
    pins: tuple[BlockPin, ...]
    internal_nets: tuple[str, ...] = ()
    score: float = 0.0
    template_name: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.block_id, "Block.block_id")
        _require_non_empty(self.block_type, "Block.block_type")


@dataclass(frozen=True, slots=True)
class _RuleSpec:
    block_type: str
    rule: Rule
    pin_specs: tuple[tuple[str, str, str | None, int], ...]
    template_name: str
    base_score: float


def _mvp_rule_specs() -> tuple[_RuleSpec, ...]:
    a = Var("A")
    b = Var("B")
    y = Var("Y")
    vdd = Var("VDD")
    vss = Var("VSS")
    left = Var("L")
    right = Var("R")
    en_n = Var("EN_N")
    en_p = Var("EN_P")

    return (
        _RuleSpec(
            block_type="NAND2",
            rule=Rule(
                name="nand2",
                node_constraints={
                    "A": NodeConstraint(is_port=True),
                    "B": NodeConstraint(is_port=True),
                    "Y": NodeConstraint(is_port=True),
                    "VDD": NodeConstraint(
                        net_role=NetRole.POWER.value,
                        is_port=True,
                    ),
                    "VSS": NodeConstraint(
                        net_role=NetRole.GROUND.value,
                        is_port=True,
                    ),
                },
                edges=(
                    EdgePat(
                        u=y,
                        v=vss,
                        kind="NMOS",
                        expr=SerPat((LeafPat(a), LeafPat(b))),
                    ),
                    EdgePat(
                        u=y,
                        v=vdd,
                        kind="PMOS",
                        expr=ParPat((LeafPat(a), LeafPat(b))),
                    ),
                ),
            ),
            pin_specs=(
                ("A", "A", "left", 0),
                ("B", "B", "left", 1),
                ("Y", "Y", "right", 0),
                ("VDD", "VDD", "top", 0),
                ("VSS", "VSS", "bottom", 0),
            ),
            template_name="nand2",
            base_score=50.0,
        ),
        _RuleSpec(
            block_type="NOR2",
            rule=Rule(
                name="nor2",
                node_constraints={
                    "A": NodeConstraint(is_port=True),
                    "B": NodeConstraint(is_port=True),
                    "Y": NodeConstraint(is_port=True),
                    "VDD": NodeConstraint(
                        net_role=NetRole.POWER.value,
                        is_port=True,
                    ),
                    "VSS": NodeConstraint(
                        net_role=NetRole.GROUND.value,
                        is_port=True,
                    ),
                },
                edges=(
                    EdgePat(
                        u=y,
                        v=vss,
                        kind="NMOS",
                        expr=ParPat((LeafPat(a), LeafPat(b))),
                    ),
                    EdgePat(
                        u=y,
                        v=vdd,
                        kind="PMOS",
                        expr=SerPat((LeafPat(a), LeafPat(b))),
                    ),
                ),
            ),
            pin_specs=(
                ("A", "A", "left", 0),
                ("B", "B", "left", 1),
                ("Y", "Y", "right", 0),
                ("VDD", "VDD", "top", 0),
                ("VSS", "VSS", "bottom", 0),
            ),
            template_name="nor2",
            base_score=50.0,
        ),
        _RuleSpec(
            block_type="TG",
            rule=Rule(
                name="tg",
                node_constraints={
                    "L": NodeConstraint(
                        net_role=NetRole.SIGNAL.value,
                        is_port=True,
                    ),
                    "R": NodeConstraint(
                        net_role=NetRole.SIGNAL.value,
                        is_port=True,
                    ),
                    "EN_N": NodeConstraint(is_port=True),
                    "EN_P": NodeConstraint(is_port=True),
                },
                edges=(
                    EdgePat(u=left, v=right, kind="NMOS", expr=LeafPat(en_n)),
                    EdgePat(u=left, v=right, kind="PMOS", expr=LeafPat(en_p)),
                ),
            ),
            pin_specs=(
                ("L", "L", "left", 0),
                ("R", "R", "right", 0),
                ("EN_N", "EN_N", "top", 0),
                ("EN_P", "EN_P", "bottom", 0),
            ),
            template_name="tg",
            base_score=45.0,
        ),
        _RuleSpec(
            block_type="INV",
            rule=Rule(
                name="inv",
                node_constraints={
                    "A": NodeConstraint(is_port=True),
                    "Y": NodeConstraint(is_port=True),
                    "VDD": NodeConstraint(
                        net_role=NetRole.POWER.value,
                        is_port=True,
                    ),
                    "VSS": NodeConstraint(
                        net_role=NetRole.GROUND.value,
                        is_port=True,
                    ),
                },
                edges=(
                    EdgePat(u=y, v=vdd, kind="PMOS", expr=LeafPat(a)),
                    EdgePat(u=y, v=vss, kind="NMOS", expr=LeafPat(a)),
                ),
            ),
            pin_specs=(
                ("A", "A", "left", 0),
                ("Y", "Y", "right", 0),
                ("VDD", "VDD", "top", 0),
                ("VSS", "VSS", "bottom", 0),
            ),
            template_name="inv",
            base_score=40.0,
        ),
    )


def extract_block_candidates(graph: SwitchGraph) -> list[BlockCandidate]:
    """Extract deterministic MVP block candidates from a reduced switch graph."""

    candidates: list[BlockCandidate] = []
    for spec in _mvp_rule_specs():
        matches = find_rule_matches(graph, spec.rule)
        prepared_matches = [
            (match, _match_devices(graph, match), tuple(sorted(match.bindings.items())))
            for match in matches
        ]
        ordered_matches = sorted(
            prepared_matches,
            key=lambda item: (
                item[1],
                item[2],
            ),
        )
        for index, (match, devices, _bindings_key) in enumerate(ordered_matches):
            if not devices:
                continue
            score = spec.base_score + float(len(devices))
            candidate_id = f"{spec.block_type}:{index}"
            pins = _pins_from_match(spec.pin_specs, match)
            candidates.append(
                BlockCandidate(
                    candidate_id=candidate_id,
                    block_type=spec.block_type,
                    devices=devices,
                    pins=pins,
                    score=score,
                    template_name=spec.template_name,
                )
            )

    return sorted(candidates, key=lambda c: (-c.score, c.candidate_id))


def select_blocks(candidates: list[BlockCandidate]) -> list[Block]:
    """Select non-overlapping block candidates using a greedy score order."""

    ordered = sorted(candidates, key=lambda c: (-c.score, c.candidate_id))
    used_devices: set[str] = set()
    selected: list[Block] = []
    for candidate in ordered:
        candidate_devices = set(candidate.devices)
        if used_devices.intersection(candidate_devices):
            continue
        used_devices.update(candidate_devices)
        selected.append(
            Block(
                block_id=candidate.candidate_id,
                block_type=candidate.block_type,
                devices=candidate.devices,
                pins=candidate.pins,
                internal_nets=(),
                score=candidate.score,
                template_name=candidate.template_name,
            )
        )
    return selected


def extract_blocks(graph: SwitchGraph) -> list[Block]:
    """Extract finalized MVP blocks, appending one residual block if needed."""

    selected = select_blocks(extract_block_candidates(graph))
    covered_devices = set(chain.from_iterable(block.devices for block in selected))
    all_devices = _all_device_instances(graph)
    uncovered_devices = tuple(sorted(all_devices - covered_devices))
    if uncovered_devices:
        selected.append(_build_residual_block(graph, uncovered_devices))
    return selected


def _pins_from_match(
    pin_specs: tuple[tuple[str, str, str | None, int], ...], match: RuleMatch
) -> tuple[BlockPin, ...]:
    pins: list[BlockPin] = []
    for pin_name, var_name, side_hint, order_hint in pin_specs:
        net = match.bindings.get(var_name)
        if net is None:
            raise ValueError(f"Missing binding '{var_name}' while building block pins")
        pins.append(
            BlockPin(
                name=pin_name,
                net=net,
                side_hint=side_hint,
                order_hint=order_hint,
            )
        )
    return tuple(pins)


def _match_devices(graph: SwitchGraph, match: RuleMatch) -> tuple[str, ...]:
    instances: set[str] = set()
    for edge in match.edges:
        data = graph.graph.get_edge_data(edge.u, edge.v, edge.key)
        if data is None:
            raise ValueError(
                f"Matched edge {edge.u}-{edge.v}:{edge.key} not found in graph"
            )
        instances.update(_edge_instances(data, fallback=edge.key))
    return tuple(sorted(instances))


def _all_device_instances(graph: SwitchGraph) -> set[str]:
    instances: set[str] = set()
    for _u, _v, key, data in graph.graph.edges(keys=True, data=True):
        instances.update(_edge_instances(data, fallback=str(key)))
    return instances


def _build_residual_block(
    graph: SwitchGraph, uncovered_devices: tuple[str, ...]
) -> Block:
    nets: set[str] = set()
    uncovered = set(uncovered_devices)
    for u, v, key, data in graph.graph.edges(keys=True, data=True):
        edge_instances = _edge_instances(data, fallback=str(key))
        if not uncovered.intersection(edge_instances):
            continue
        nets.add(str(u))
        nets.add(str(v))
        gate = data.get("gate")
        body = data.get("body")
        if isinstance(gate, str):
            nets.add(gate)
        if isinstance(body, str):
            nets.add(body)

    ordered_nets = sorted(nets)
    pins = tuple(
        BlockPin(
            name=net,
            net=net,
            side_hint=None,
            order_hint=index,
        )
        for index, net in enumerate(ordered_nets)
    )
    internal_nets = tuple(
        net
        for net in ordered_nets
        if (graph.graph.nodes.get(net, {}).get("is_port") is not True)
    )
    return Block(
        block_id="RESIDUAL:0",
        block_type="RESIDUAL",
        devices=uncovered_devices,
        pins=pins,
        internal_nets=internal_nets,
        score=-1.0,
        template_name="residual",
    )


def _edge_instances(data: dict[str, object], *, fallback: str) -> set[str]:
    raw = data.get("instances")
    if isinstance(raw, tuple):
        return {item for item in raw if isinstance(item, str)}
    if isinstance(raw, list):
        return {item for item in raw if isinstance(item, str)}
    if isinstance(raw, str):
        return {raw}
    return {fallback}

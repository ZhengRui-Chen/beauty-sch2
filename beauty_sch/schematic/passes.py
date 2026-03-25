"""SwitchGraph reduction passes: MERGE, PAR, SER.

These passes operate on `SwitchGraph` (nets as nodes, MOS devices as D/S edges).

Passes:
- MERGE: physical leaf merge ("finger") for identical leaf MOS edges.
- PAR: parallel reduction for edges sharing the same diffusion endpoints.
- SER: series reduction through diffusion-only intermediate nets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain

import networkx as nx

from beauty_sch.cdl.connectivity import NetRole
from beauty_sch.errors import BeautySchError
from beauty_sch.schematic.expr import (
    Expr,
    LeafExpr,
    ParExpr,
    ParTerm,
    SerExpr,
    make_par_expr,
    make_ser_expr,
)
from beauty_sch.schematic.switchgraph import SwitchGraph


class SwitchGraphPassError(BeautySchError):
    """Raised when a reduction pass encounters invalid SwitchGraph data."""


@dataclass(frozen=True, slots=True)
class SwitchGraphPassResult:
    """Result of a single reduction pass."""

    graph: SwitchGraph
    merges: int

    @property
    def changed(self) -> bool:
        return self.merges > 0


type PassFn = Callable[[SwitchGraph], SwitchGraphPassResult]


def reduce_to_fixedpoint(
    graph: SwitchGraph,
    *,
    passes: tuple[PassFn, ...] | None = None,
    max_iters: int = 50,
) -> SwitchGraph:
    """Apply reduction passes until no pass reports changes.

    This is a convenience helper to build a stable "logic view" graph suitable
    for deterministic rendering and pattern matching.

    Args:
        graph: Input `SwitchGraph`.
        passes: Pass functions to apply, in order, per iteration.
        max_iters: Maximum number of outer iterations before giving up.

    Returns:
        The reduced `SwitchGraph`.

    Raises:
        SwitchGraphPassError: If `max_iters` is reached without convergence.
    """

    if max_iters <= 0:
        raise SwitchGraphPassError("max_iters must be > 0")

    resolved_passes = passes or (pass_merge, pass_ser, pass_par)

    current = graph
    for _ in range(max_iters):
        changed_any = False
        for fn in resolved_passes:
            result = fn(current)
            current = result.graph
            changed_any |= result.changed
        if not changed_any:
            return current

    raise SwitchGraphPassError("Reduction did not converge within max_iters")


def pass_merge(graph: SwitchGraph) -> SwitchGraphPassResult:
    """MERGE pass: merge identical leaf MOS edges (physical finger merge).

    Two leaf edges are mergeable when all of the following match:
    - endpoints `{d, s}` (order-insensitive)
    - `kind`
    - `body`
    - `gate` (leaf `LeafExpr.gate`)
    - `model` (if present; `None` is treated as a value)

    The merged edge keeps `expr=LeafExpr(gate=...)` and aggregates:
    - `instances` (union, sorted)
    - `phys_mult` (sum)
    """

    g_in = graph.graph
    out = _clone_nodes(g_in)

    groups: dict[tuple[frozenset[str], str, str, str, str | None], list[_EdgeRef]] = {}
    for u, v, key, data in g_in.edges(keys=True, data=True):
        expr = data.get("expr")
        if not isinstance(expr, LeafExpr):
            _copy_edge(out, u, v, key, data)
            continue

        kind = _require_str(data.get("kind"), "kind")
        body = _require_str(data.get("body"), "body")
        model = data.get("model")
        model_value = model if isinstance(model, str) else None
        endpoints = frozenset((u, v))
        leaf_sig = (endpoints, kind, body, expr.gate, model_value)
        groups.setdefault(leaf_sig, []).append(
            _EdgeRef(u=u, v=v, key=str(key), data=data)
        )

    merges = 0
    for _sig, edges in groups.items():
        if len(edges) == 1:
            e = edges[0]
            _copy_edge(out, e.u, e.v, e.key, e.data)
            continue

        merges += 1
        representative_key = min(
            (inst for e in edges for inst in _edge_instances(e.data)), default="merge"
        )
        rep = edges[0]
        rep_data = dict(rep.data)

        merged_instances = sorted(
            set(chain.from_iterable(_edge_instances(e.data) for e in edges))
        )
        merged_phys_mult = sum(_edge_phys_mult(e.data) for e in edges)

        rep_expr = rep_data.get("expr")
        if not isinstance(rep_expr, LeafExpr):
            raise SwitchGraphPassError(
                "MERGE expected leaf expr for representative edge"
            )

        rep_data["instances"] = tuple(merged_instances)
        rep_data["phys_mult"] = merged_phys_mult
        rep_data["gate"] = rep_expr.gate
        rep_data["internal_nets"] = ()

        _copy_edge(out, rep.u, rep.v, representative_key, rep_data)

    return SwitchGraphPassResult(graph=SwitchGraph(graph=out), merges=merges)


def pass_par(graph: SwitchGraph) -> SwitchGraphPassResult:
    """PAR pass: reduce parallel edges sharing diffusion endpoints.

    Edges are grouped by:
    - endpoints `{d, s}` (order-insensitive)
    - `kind`
    - `body`
    - `model` (optional; `None` is treated as a value)

    For each group with >=2 edges, a single edge is produced with:
    - `expr=ParExpr(...)` (canonicalized; identical child expr merged by `mult`)
    - `instances` aggregated (union, sorted)
    - `internal_nets` aggregated (union, sorted)
    """

    g_in = graph.graph
    out = _clone_nodes(g_in)

    groups: dict[tuple[frozenset[str], str, str, str | None], list[_EdgeRef]] = {}
    for u, v, key, data in g_in.edges(keys=True, data=True):
        kind = _require_str(data.get("kind"), "kind")
        body = _require_str(data.get("body"), "body")
        model = data.get("model")
        model_value = model if isinstance(model, str) else None
        sig = (frozenset((u, v)), kind, body, model_value)
        groups.setdefault(sig, []).append(_EdgeRef(u=u, v=v, key=str(key), data=data))

    merges = 0
    edge_id = 0
    for _sig, edges in groups.items():
        if len(edges) == 1:
            e = edges[0]
            _copy_edge(out, e.u, e.v, e.key, e.data)
            continue

        merges += 1
        terms: list[ParTerm] = []
        merged_instances: set[str] = set()
        merged_internal_nets: set[str] = set()
        for e in edges:
            expr = _require_expr(e.data.get("expr"))
            terms.append(ParTerm(expr=expr, mult=1))
            merged_instances.update(_edge_instances(e.data))
            merged_internal_nets.update(_edge_internal_nets(e.data))

        new_expr = make_par_expr(terms)

        rep = edges[0]
        rep_data: dict[str, object] = {
            "kind": _require_str(rep.data.get("kind"), "kind"),
            "body": _require_str(rep.data.get("body"), "body"),
            "model": rep.data.get("model")
            if isinstance(rep.data.get("model"), str)
            else None,
            "expr": new_expr,
            "gate": None,
            "instances": tuple(sorted(merged_instances)),
            "phys_mult": None,
            "internal_nets": tuple(sorted(merged_internal_nets)),
        }

        key = f"par:{edge_id}"
        edge_id += 1
        _copy_edge(out, rep.u, rep.v, key, rep_data)

    return SwitchGraphPassResult(graph=SwitchGraph(graph=out), merges=merges)


def pass_ser(graph: SwitchGraph) -> SwitchGraphPassResult:
    """SER pass: reduce series edges through diffusion-only intermediate nets.

    A net `m` is eligible as a collapsible intermediate when:
    - `diffusion_only` is true
    - `is_port` is false
    - `net_role` is not POWER/GROUND
    - current graph `degree(m) == 2`

    The two incident edges must also match in:
    - `kind`
    - `body`

    The two edges are replaced with a single edge between the boundary nets.
    """

    g = _clone_graph(graph.graph)

    merges = 0
    edge_id = 0
    while True:
        merged_any = False
        for mid in sorted(g.nodes):
            if not _is_series_mid_net(g.nodes[mid]):
                continue
            if g.degree(mid) != 2:
                continue

            incidents = list(g.edges(mid, keys=True, data=True))
            if len(incidents) != 2:
                continue

            (u1, v1, k1, d1), (u2, v2, k2, d2) = incidents
            if u1 != mid or u2 != mid:
                # Undirected graph should report `u==mid` for `edges(mid, ...)`.
                continue

            nbr1 = v1
            nbr2 = v2
            if nbr1 == nbr2:
                continue

            kind1 = _require_str(d1.get("kind"), "kind")
            kind2 = _require_str(d2.get("kind"), "kind")
            if kind1 != kind2:
                continue

            body1 = _require_str(d1.get("body"), "body")
            body2 = _require_str(d2.get("body"), "body")
            if body1 != body2:
                continue

            expr1 = _require_expr(d1.get("expr"))
            expr2 = _require_expr(d2.get("expr"))

            merged_expr = make_ser_expr([expr1, expr2])
            merged_instances = sorted(set(_edge_instances(d1) + _edge_instances(d2)))
            merged_internal_nets = sorted(
                set(_edge_internal_nets(d1) + _edge_internal_nets(d2) + (mid,))
            )

            model1 = d1.get("model")
            model2 = d2.get("model")
            merged_model: str | None
            if isinstance(model1, str) and isinstance(model2, str) and model1 == model2:
                merged_model = model1
            else:
                merged_model = None

            g.remove_edge(u1, v1, k1)
            g.remove_edge(u2, v2, k2)

            new_key = f"ser:{edge_id}"
            edge_id += 1
            g.add_edge(
                nbr1,
                nbr2,
                key=new_key,
                kind=kind1,
                body=body1,
                model=merged_model,
                gate=None,
                expr=merged_expr,
                instances=tuple(merged_instances),
                phys_mult=None,
                internal_nets=tuple(merged_internal_nets),
            )

            merges += 1
            merged_any = True
            break

        if not merged_any:
            break

    return SwitchGraphPassResult(graph=SwitchGraph(graph=g), merges=merges)


@dataclass(frozen=True, slots=True)
class _EdgeRef:
    u: str
    v: str
    key: str
    data: dict[str, object]


def _clone_nodes(g_in: nx.MultiGraph[str]) -> nx.MultiGraph[str]:
    out: nx.MultiGraph[str] = nx.MultiGraph()
    out.graph.update(g_in.graph)
    for node, attrs in g_in.nodes.items():
        out.add_node(node, **dict(attrs))
    return out


def _clone_graph(g_in: nx.MultiGraph[str]) -> nx.MultiGraph[str]:
    out = _clone_nodes(g_in)
    for u, v, key, data in g_in.edges(keys=True, data=True):
        _copy_edge(out, u, v, str(key), data)
    return out


def _copy_edge(
    g: nx.MultiGraph[str], u: str, v: str, key: str, data: dict[str, object]
) -> None:
    g.add_edge(u, v, key=key, **dict(data))


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise SwitchGraphPassError(
            f"Missing/invalid edge attribute {name!r}: {value!r}"
        )
    return value


def _require_expr(value: object) -> Expr:
    if isinstance(value, (LeafExpr, SerExpr, ParExpr)):
        return value
    raise SwitchGraphPassError(f"Missing/invalid edge expr: {value!r}")


def _edge_instances(edge_data: dict[str, object]) -> tuple[str, ...]:
    instances = edge_data.get("instances")
    if (
        isinstance(instances, tuple)
        and all(isinstance(name, str) for name in instances)
        and instances
    ):
        return instances
    return ()


def _edge_phys_mult(edge_data: dict[str, object]) -> int:
    mult = edge_data.get("phys_mult")
    if isinstance(mult, int) and mult > 0:
        return mult
    instances = _edge_instances(edge_data)
    return len(instances) if instances else 1


def _edge_internal_nets(edge_data: dict[str, object]) -> tuple[str, ...]:
    internal = edge_data.get("internal_nets")
    if isinstance(internal, tuple) and all(isinstance(n, str) for n in internal):
        return internal
    return ()


def _is_series_mid_net(node_attrs: dict[str, object]) -> bool:
    if node_attrs.get("is_port") is True:
        return False

    role = node_attrs.get("net_role")
    if role in {NetRole.POWER.value, NetRole.GROUND.value}:
        return False

    return node_attrs.get("diffusion_only") is True

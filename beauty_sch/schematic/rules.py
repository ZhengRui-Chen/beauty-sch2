"""Rule-based subgraph matching on reduced `SwitchGraph`.

This module provides a small, typed DSL for writing pattern rules over the
net-level `SwitchGraph` after reduction passes (MERGE/SER/PAR). The intent is
to make it easy to recognize common CMOS macro structures (inverter, NAND, ...)
based on:

- Topology: which nets are connected by diffusion edges.
- Device kind: NMOS vs PMOS.
- Reduced conduction structure encoded in `Expr` (`LeafExpr`/`SerExpr`/`ParExpr`).

The matcher supports *variable binding* across the whole rule: a `Var("A")`
appearing in multiple places must resolve to the same net name in a match.

Example:
    >>> from beauty_sch.cdl.connectivity import NetRole
    >>> from beauty_sch.schematic.rules import (
    ...     EdgePat,
    ...     LeafPat,
    ...     NodeConstraint,
    ...     ParPat,
    ...     Rule,
    ...     SerPat,
    ...     Var,
    ...     find_rule_matches,
    ... )
    >>> A = Var("A")
    >>> B = Var("B")
    >>> OUT = Var("OUT")
    >>> VDD = Var("VDD")
    >>> VSS = Var("VSS")
    >>> nand2 = Rule(
    ...     name="nand2_core",
    ...     node_constraints={
    ...         "VDD": NodeConstraint(net_role=NetRole.POWER.value),
    ...         "VSS": NodeConstraint(net_role=NetRole.GROUND.value),
    ...         "A": NodeConstraint(is_port=True),
    ...         "B": NodeConstraint(is_port=True),
    ...     },
    ...     edges=(
    ...         EdgePat(
    ...             u=OUT,
    ...             v=VSS,
    ...             kind="NMOS",
    ...             expr=SerPat((LeafPat(A), LeafPat(B))),
    ...         ),
    ...         EdgePat(
    ...             u=OUT,
    ...             v=VDD,
    ...             kind="PMOS",
    ...             expr=ParPat((LeafPat(A), LeafPat(B))),
    ...         ),
    ...     ),
    ... )
    >>> matches = find_rule_matches(reduced_switchgraph, nand2)

Notes:
    - For matching purposes, a `ParExpr` with a single term (any multiplicity)
      is treated as equivalent to that term's expression. This makes rules
      robust to sizing/fingering differences that only affect multiplicity.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from beauty_sch.schematic.expr import Expr, LeafExpr, ParExpr, SerExpr
from beauty_sch.schematic.switchgraph import SwitchGraph


@dataclass(frozen=True, slots=True)
class Var:
    """A named variable in a rule pattern.

    A `Var` binds to a concrete net name (string) when a rule matches.
    """

    name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Var.name must be non-empty")


type NetRef = str | Var


@dataclass(frozen=True, slots=True)
class NodeConstraint:
    """Optional constraints applied when a `Var` is bound to a net node."""

    net_role: str | None = None
    is_port: bool | None = None
    diffusion_only: bool | None = None


@dataclass(frozen=True, slots=True)
class LeafPat:
    """Match a `LeafExpr` controlled by one gate net."""

    gate: NetRef


@dataclass(frozen=True, slots=True)
class SerPat:
    """Match a commutative `SerExpr` of sub-patterns."""

    terms: tuple[ExprPat, ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("SerPat.terms must be non-empty")


@dataclass(frozen=True, slots=True)
class ParPat:
    """Match a commutative `ParExpr` of sub-patterns.

    Multiplicity is intentionally ignored; only the *set of branch structures*
    is matched.
    """

    terms: tuple[ExprPat, ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("ParPat.terms must be non-empty")


type ExprPat = LeafPat | SerPat | ParPat


@dataclass(frozen=True, slots=True)
class EdgePat:
    """Match one diffusion edge in a `SwitchGraph`."""

    u: NetRef
    v: NetRef
    kind: str | None = None
    body: NetRef | None = None
    expr: ExprPat | None = None


@dataclass(frozen=True, slots=True)
class Rule:
    """A named set of edge patterns and node constraints."""

    name: str
    edges: tuple[EdgePat, ...]
    node_constraints: dict[str, NodeConstraint] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Rule.name must be non-empty")
        if not self.edges:
            raise ValueError("Rule.edges must be non-empty")
        if self.node_constraints is not None:
            for key, constraint in self.node_constraints.items():
                if not key:
                    raise ValueError("Rule.node_constraints contains an empty key")
                if not isinstance(constraint, NodeConstraint):
                    raise TypeError(
                        "Rule.node_constraints values must be NodeConstraint instances"
                    )

    @property
    def constraints(self) -> dict[str, NodeConstraint]:
        """Return node constraints as a concrete dict (may be empty)."""

        return self.node_constraints or {}


@dataclass(frozen=True, slots=True)
class EdgeId:
    """A stable identifier for an undirected multi-edge in a `SwitchGraph`."""

    u: str
    v: str
    key: str


@dataclass(frozen=True, slots=True)
class RuleMatch:
    """A successful rule match with concrete bindings and chosen edges."""

    rule_name: str
    bindings: dict[str, str]
    edges: tuple[EdgeId, ...]


type Bindings = dict[str, str]


def find_rule_matches(
    graph: SwitchGraph, rule: Rule, *, max_matches: int | None = None
) -> list[RuleMatch]:
    """Return all matches of `rule` in `graph`.

    Args:
        graph: Reduced `SwitchGraph` to search.
        rule: Rule to match.
        max_matches: Optional cap to stop early (useful for interactive use).

    Returns:
        A list of `RuleMatch` objects.
    """

    g = graph.graph
    constraints = rule.constraints

    matches: list[RuleMatch] = []
    seen: set[tuple[tuple[tuple[str, str], ...], tuple[EdgeId, ...]]] = set()

    def backtrack(
        edge_index: int,
        env: Bindings,
        used_edges: set[EdgeId],
        chosen: list[EdgeId],
    ) -> None:
        if max_matches is not None and len(matches) >= max_matches:
            return

        if edge_index >= len(rule.edges):
            bindings_key = tuple(sorted(env.items()))
            edges_key = tuple(sorted(chosen, key=lambda e: (e.u, e.v, e.key)))
            sig = (bindings_key, edges_key)
            if sig in seen:
                return
            seen.add(sig)
            matches.append(
                RuleMatch(
                    rule_name=rule.name,
                    bindings=dict(env),
                    edges=tuple(edges_key),
                )
            )
            return

        pat = rule.edges[edge_index]
        for u, v, key, data in g.edges(keys=True, data=True):
            edge_id = _edge_id(u, v, key)
            if edge_id in used_edges:
                continue

            for env2 in _match_edge_pat(g, data, u, v, pat, env, constraints):
                used_edges.add(edge_id)
                chosen.append(edge_id)
                backtrack(edge_index + 1, env2, used_edges, chosen)
                chosen.pop()
                used_edges.remove(edge_id)

    backtrack(0, {}, set(), [])
    return matches


def _edge_id(u: str, v: str, key: object) -> EdgeId:
    ku = str(u)
    kv = str(v)
    kkey = str(key)
    if ku <= kv:
        return EdgeId(u=ku, v=kv, key=kkey)
    return EdgeId(u=kv, v=ku, key=kkey)


def _match_edge_pat(
    g: nx.MultiGraph[str],
    data: dict[str, object],
    u: str,
    v: str,
    pat: EdgePat,
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> list[Bindings]:
    if pat.kind is not None:
        kind = data.get("kind")
        if kind != pat.kind:
            return []

    envs: list[Bindings] = _match_undirected_endpoints(
        g, u, v, pat.u, pat.v, env, constraints
    )
    if not envs:
        return []

    out: list[Bindings] = []
    for env2 in envs:
        env3 = env2

        if pat.body is not None:
            body = data.get("body")
            if not isinstance(body, str):
                continue
            body_env = _match_net_ref(g, pat.body, body, env3, constraints)
            if body_env is None:
                continue
            env3 = body_env

        if pat.expr is not None:
            expr_value = data.get("expr")
            if not isinstance(expr_value, (LeafExpr, SerExpr, ParExpr)):
                continue
            for env4 in _match_expr(g, expr_value, pat.expr, env3, constraints):
                out.append(env4)
        else:
            out.append(env3)

    return _dedupe_envs(out)


def _match_undirected_endpoints(
    g: nx.MultiGraph[str],
    u: str,
    v: str,
    pu: NetRef,
    pv: NetRef,
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> list[Bindings]:
    out: list[Bindings] = []

    env1 = _match_net_ref(g, pu, u, env, constraints)
    if env1 is not None:
        env1b = _match_net_ref(g, pv, v, env1, constraints)
        if env1b is not None:
            out.append(env1b)

    env2 = _match_net_ref(g, pu, v, env, constraints)
    if env2 is not None:
        env2b = _match_net_ref(g, pv, u, env2, constraints)
        if env2b is not None:
            out.append(env2b)

    deduped = _dedupe_envs(out)

    if (
        isinstance(pu, Var)
        and isinstance(pv, Var)
        and pu.name != pv.name
        and pu.name not in env
        and pv.name not in env
        and constraints.get(pu.name) == constraints.get(pv.name)
    ):
        lo_var, hi_var = sorted((pu.name, pv.name))
        canonical: list[Bindings] = []
        for candidate in deduped:
            lo_val = candidate.get(lo_var)
            hi_val = candidate.get(hi_var)
            if lo_val is None or hi_val is None:
                continue
            if lo_val <= hi_val:
                canonical.append(candidate)
        return canonical

    return deduped


def _match_net_ref(
    g: nx.MultiGraph[str],
    ref: NetRef,
    value: str,
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> Bindings | None:
    if isinstance(ref, Var):
        return _bind_var(g, ref.name, value, env, constraints)
    return env if ref == value else None


def _bind_var(
    g: nx.MultiGraph[str],
    name: str,
    value: str,
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> Bindings | None:
    existing = env.get(name)
    if existing is not None and existing != value:
        return None

    constraint = constraints.get(name)
    if constraint is not None:
        attrs = g.nodes.get(value)
        if attrs is None:
            return None
        if not _node_satisfies(attrs, constraint):
            return None

    if existing == value:
        return env

    out = dict(env)
    out[name] = value
    return out


def _node_satisfies(attrs: dict[str, object], constraint: NodeConstraint) -> bool:
    if constraint.net_role is not None:
        if attrs.get("net_role") != constraint.net_role:
            return False

    if constraint.is_port is not None:
        if (attrs.get("is_port") is True) != constraint.is_port:
            return False

    if constraint.diffusion_only is not None:
        if (attrs.get("diffusion_only") is True) != constraint.diffusion_only:
            return False

    return True


def _match_expr(
    g: nx.MultiGraph[str],
    expr: Expr,
    pat: ExprPat,
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> list[Bindings]:
    norm = _normalize_expr(expr)

    if isinstance(pat, LeafPat):
        if not isinstance(norm, LeafExpr):
            return []
        bound = _match_net_ref(g, pat.gate, norm.gate, env, constraints)
        return [] if bound is None else [bound]

    if isinstance(pat, SerPat):
        if len(pat.terms) == 1:
            return _match_expr(g, norm, pat.terms[0], env, constraints)
        if not isinstance(norm, SerExpr):
            return []
        if len(norm.terms) != len(pat.terms):
            return []
        return _match_commutative_terms(
            g, list(norm.terms), list(pat.terms), env, constraints
        )

    if isinstance(pat, ParPat):
        if len(pat.terms) == 1:
            return _match_expr(g, norm, pat.terms[0], env, constraints)
        if not isinstance(norm, ParExpr):
            return []
        branches = [t.expr for t in norm.terms]
        if len(branches) != len(pat.terms):
            return []
        return _match_commutative_terms(g, branches, list(pat.terms), env, constraints)

    raise AssertionError(f"Unhandled pattern type: {type(pat)!r}")


def _normalize_expr(expr: Expr) -> Expr:
    out = expr
    while True:
        if isinstance(out, ParExpr) and len(out.terms) == 1:
            out = out.terms[0].expr
            continue
        if isinstance(out, SerExpr) and len(out.terms) == 1:
            out = out.terms[0]
            continue
        return out


def _match_commutative_terms(
    g: nx.MultiGraph[str],
    expr_terms: list[Expr],
    pat_terms: list[ExprPat],
    env: Bindings,
    constraints: dict[str, NodeConstraint],
) -> list[Bindings]:
    if len(expr_terms) != len(pat_terms):
        return []

    sorted_pats = sorted(pat_terms, key=_expr_pat_sort_key)
    results: list[Bindings] = []

    def rec(i: int, current: Bindings, remaining: list[Expr]) -> None:
        if i >= len(sorted_pats):
            results.append(current)
            return

        pat = sorted_pats[i]
        for idx, candidate in enumerate(list(remaining)):
            envs = _match_expr(g, candidate, pat, current, constraints)
            if not envs:
                continue
            next_remaining = remaining[:idx] + remaining[idx + 1 :]
            for next_env in envs:
                rec(i + 1, next_env, next_remaining)

    rec(0, env, expr_terms)
    return _dedupe_envs(results)


def _expr_pat_sort_key(pat: ExprPat) -> tuple[object, ...]:
    if isinstance(pat, LeafPat):
        return ("L", _net_ref_sort_key(pat.gate))
    if isinstance(pat, SerPat):
        return ("S", tuple(_expr_pat_sort_key(t) for t in pat.terms))
    if isinstance(pat, ParPat):
        return ("P", tuple(_expr_pat_sort_key(t) for t in pat.terms))
    raise AssertionError(f"Unhandled pattern type: {type(pat)!r}")


def _net_ref_sort_key(ref: NetRef) -> tuple[str, str]:
    if isinstance(ref, Var):
        return ("V", ref.name)
    return ("C", ref)


def _dedupe_envs(envs: list[Bindings]) -> list[Bindings]:
    seen: set[tuple[tuple[str, str], ...]] = set()
    out: list[Bindings] = []
    for env in envs:
        key = tuple(sorted(env.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(env)
    return out

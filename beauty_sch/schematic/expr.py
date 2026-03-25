"""Structural expressions for reduced switch networks.

These expressions are *not* boolean logic evaluation. They are only used to
preserve the series/parallel structure of a reduced transistor network so it can
be rendered and pattern-matched deterministically.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LeafExpr:
    """A single MOS edge controlled by one gate net."""

    gate: str


@dataclass(frozen=True, slots=True)
class SerExpr:
    """A series composition of expressions (commutative for canonicalization)."""

    terms: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class ParTerm:
    """A parallel branch term with an integer multiplicity."""

    expr: Expr
    mult: int


@dataclass(frozen=True, slots=True)
class ParExpr:
    """A parallel composition of expressions."""

    terms: tuple[ParTerm, ...]


type Expr = LeafExpr | SerExpr | ParExpr


def make_ser_expr(terms: Iterable[Expr]) -> Expr:
    """Create a canonical series expression from child terms.

    Notes:
        - Nested `SerExpr` nodes are flattened.
        - Terms are sorted by structural signature for determinism.
        - Single-term series are unwrapped.
    """

    flattened: list[Expr] = []
    for term in terms:
        if isinstance(term, SerExpr):
            flattened.extend(term.terms)
        else:
            flattened.append(term)

    flattened.sort(key=expr_sort_key)
    if len(flattened) == 1:
        return flattened[0]
    return SerExpr(terms=tuple(flattened))


def make_par_expr(terms: Iterable[ParTerm]) -> Expr:
    """Create a canonical parallel expression from (expr, mult) terms.

    Notes:
        - Nested `ParExpr` nodes are flattened (multiplicity is multiplied).
        - Identical branch expressions are merged by summing multiplicities.
        - Branches are sorted by structural signature for determinism.
        - Single-branch parallel with `mult==1` is unwrapped.
    """

    counts: dict[Expr, int] = {}

    for term in terms:
        if term.mult <= 0:
            continue

        expr = term.expr
        mult = term.mult
        if isinstance(expr, ParExpr):
            for nested in expr.terms:
                counts[nested.expr] = counts.get(nested.expr, 0) + mult * nested.mult
        else:
            counts[expr] = counts.get(expr, 0) + mult

    merged_terms = [
        ParTerm(expr=expr, mult=mult) for expr, mult in counts.items() if mult > 0
    ]
    merged_terms.sort(key=lambda t: expr_sort_key(t.expr))

    if len(merged_terms) == 1 and merged_terms[0].mult == 1:
        return merged_terms[0].expr
    return ParExpr(terms=tuple(merged_terms))


def expr_sort_key(expr: Expr) -> tuple[object, ...]:
    """Return a stable, comparable key for canonical ordering of expressions."""

    return expr_signature(expr)


def expr_signature(expr: Expr) -> tuple[object, ...]:
    """Return a structural signature for an expression.

    The signature is used for deterministic ordering and for grouping identical
    structures (e.g. after a series reduction creates repeated branches).

    Notes:
        - This signature intentionally ignores any non-structural provenance
          such as original instance names and collapsed internal net names.
    """

    if isinstance(expr, LeafExpr):
        return ("L", expr.gate)
    if isinstance(expr, SerExpr):
        return ("S", tuple(expr_signature(t) for t in expr.terms))
    if isinstance(expr, ParExpr):
        return ("P", tuple((expr_signature(t.expr), t.mult) for t in expr.terms))
    raise AssertionError(f"Unhandled expression type: {type(expr)!r}")

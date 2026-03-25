"""Schematic-oriented representations and rendering helpers.

This package contains intermediate representations that are more convenient for
schematic drawing and pattern recognition than the raw bipartite netlist graph.
"""

from beauty_sch.schematic.expr import Expr, LeafExpr, ParExpr, ParTerm, SerExpr
from beauty_sch.schematic.passes import (
    SwitchGraphPassResult,
    pass_merge,
    pass_par,
    pass_ser,
    reduce_to_fixedpoint,
)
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
from beauty_sch.schematic.switchgraph import SwitchGraph, build_switchgraph

__all__ = [
    "Expr",
    "LeafExpr",
    "ParExpr",
    "ParTerm",
    "SerExpr",
    "SwitchGraph",
    "SwitchGraphPassResult",
    "build_switchgraph",
    "pass_merge",
    "pass_par",
    "pass_ser",
    "reduce_to_fixedpoint",
    "EdgePat",
    "LeafPat",
    "NodeConstraint",
    "ParPat",
    "Rule",
    "RuleMatch",
    "SerPat",
    "Var",
    "find_rule_matches",
]

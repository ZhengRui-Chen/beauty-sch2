"""Executable rule profiles shared by drawing algorithms and evaluators.

The rule set is intentionally immutable.  A complete pipeline receives one
``DrawingRuleSet`` instance and passes that same instance through every stage,
so placement, routing, tidying, rendering, and evaluation can agree on the
publication policy without duplicating hidden constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from beauty_sch.drawing.ir import DrawingStage


class CrossingPolicy(StrEnum):
    """How a routing profile treats crossings between unrelated nets."""

    FORBID = "forbid"
    PLAIN = "plain"
    EXPLICIT = "explicit"


class RuleLevel(StrEnum):
    """Whether violating a rule rejects a candidate or only worsens its cost."""

    REQUIRED = "required"
    PREFERRED = "preferred"


class DrawingRuleId(StrEnum):
    """Stable identifiers for the built-in schematic drawing rules."""

    NO_PUBLICATION_CROSSINGS = "routing.no_publication_crossings"
    MINIMIZE_UNRELATED_CROSSINGS = "routing.minimize_unrelated_crossings"
    COMPACT_LATCH_FEEDBACK = "routing.compact_latch_feedback"
    INVERTER_CENTER_TAP = "routing.inverter_center_tap"
    COMPLEMENTARY_TG_MIRROR = "placement.complementary_tg_mirror"
    COMPACT_MOTIF_PITCH = "placement.compact_motif_pitch"
    CONTROL_DATA_LABELS = "presentation.control_data_labels"
    CONVENTIONAL_BULK_HIDDEN = "presentation.conventional_bulk_hidden"
    BULK_ONLY_WELL_HIDDEN = "presentation.bulk_only_well_hidden"
    PHYSICAL_STATE_FEEDBACK = "routing.physical_state_feedback"
    MASTER_SLAVE_LATCH_TOPOLOGY = "topology.master_slave_latch"
    COMPLEMENTARY_TG_MUX_TOPOLOGY = "topology.complementary_tg_mux"
    SYMMETRIC_LATCH_TEMPLATE = "placement.symmetric_latch_template"
    SYMMETRIC_TG_MUX_LANES = "placement.symmetric_tg_mux_lanes"
    SHARED_MUX_DATA_LABELS = "presentation.shared_mux_data_labels"
    MUX_SOURCE_INPUT_LABELS = "presentation.mux_source_input_labels"
    SEPARATE_DATA_FEEDBACK_LANES = "routing.separate_data_feedback_lanes"
    LOCAL_SUPPLY_SYMBOLS = "presentation.local_supply_symbols"
    TEXT_GRAPHICS_CLEARANCE = "tidy.text_graphics_clearance"


@dataclass(frozen=True, slots=True)
class GeometryProfile:
    """Grid geometry shared by motif placement and route construction."""

    motif_pitch: int = 4
    parallel_pitch: int = 4
    stack_pitch: int = 3
    p_row: int = 5
    n_row: int = 9
    data_axis: int = 7
    rail_clearance: int = 2

    def __post_init__(self) -> None:
        """Reject geometry that cannot describe a valid two-row CMOS canvas."""

        positive_fields = {
            "motif_pitch": self.motif_pitch,
            "parallel_pitch": self.parallel_pitch,
            "stack_pitch": self.stack_pitch,
            "rail_clearance": self.rail_clearance,
        }
        invalid = tuple(name for name, value in positive_fields.items() if value <= 0)
        if invalid:
            joined = ", ".join(invalid)
            raise ValueError(f"geometry values must be positive: {joined}")
        if not self.p_row < self.data_axis < self.n_row:
            raise ValueError("geometry must satisfy p_row < data_axis < n_row")


@dataclass(frozen=True, slots=True)
class DrawingRule:
    """One named policy in a rule set."""

    rule_id: str
    level: RuleLevel
    description: str

    def __post_init__(self) -> None:
        """Require stable, non-empty rule metadata."""

        identifier = str(self.rule_id)
        object.__setattr__(self, "rule_id", identifier)
        if not identifier.strip():
            raise ValueError("rule_id must not be empty")
        if not self.description.strip():
            raise ValueError("rule description must not be empty")


@dataclass(frozen=True, slots=True)
class RuleFinding:
    """Evidence produced when an evaluator checks one drawing rule."""

    rule_id: str
    stage: DrawingStage
    level: RuleLevel
    satisfied: bool
    value: float = 0.0
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DrawingRuleSet:
    """Single injectable collection of geometry and presentation policies."""

    name: str
    geometry: GeometryProfile
    crossing_policy: CrossingPolicy
    rules: tuple[DrawingRule, ...]

    def __post_init__(self) -> None:
        """Validate the profile name and reject duplicate rule identifiers."""

        if not self.name.strip():
            raise ValueError("rule-set name must not be empty")
        identifiers = tuple(rule.rule_id for rule in self.rules)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("rule-set identifiers must be unique")

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """Return rule identifiers in deterministic evaluation order."""

        return tuple(rule.rule_id for rule in self.rules)

    def find(self, rule_id: str | DrawingRuleId) -> DrawingRule | None:
        """Return an enabled rule by identifier, or ``None`` when absent."""

        identifier = str(rule_id)
        for rule in self.rules:
            if rule.rule_id == identifier:
                return rule
        return None

    def require(self, rule_id: str | DrawingRuleId) -> DrawingRule:
        """Return an enabled rule or raise ``KeyError`` for a profile mismatch."""

        identifier = str(rule_id)
        rule = self.find(identifier)
        if rule is None:
            raise KeyError(identifier)
        return rule

    def enables(self, rule_id: str | DrawingRuleId) -> bool:
        """Return whether the named rule is active in this profile."""

        return self.find(rule_id) is not None


_IEEE_RULES = (
    DrawingRule(
        rule_id=DrawingRuleId.MINIMIZE_UNRELATED_CROSSINGS,
        level=RuleLevel.PREFERRED,
        description="Unrelated crossings add cost but do not invalidate a drawing.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.COMPACT_LATCH_FEEDBACK,
        level=RuleLevel.PREFERRED,
        description=(
            "Latch feedback may cross plainly when that keeps both loops compact."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.INVERTER_CENTER_TAP,
        level=RuleLevel.REQUIRED,
        description="Complementary inverter drains share a centered output tap.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.COMPLEMENTARY_TG_MIRROR,
        level=RuleLevel.REQUIRED,
        description="Transmission-gate MOS symbols face each other symmetrically.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.COMPACT_MOTIF_PITCH,
        level=RuleLevel.PREFERRED,
        description="Related CMOS motifs use the compact geometry profile pitch.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.CONTROL_DATA_LABELS,
        level=RuleLevel.PREFERRED,
        description=(
            "Remote controls may use labels while data remains physically wired."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.CONVENTIONAL_BULK_HIDDEN,
        level=RuleLevel.PREFERRED,
        description="Conventional implicit MOS bulk connections stay hidden.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.BULK_ONLY_WELL_HIDDEN,
        level=RuleLevel.PREFERRED,
        description=(
            "Bulk-only well ports remain electrical nets but are omitted from "
            "publication drawings."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.PHYSICAL_STATE_FEEDBACK,
        level=RuleLevel.REQUIRED,
        description="Latch state and feedback nets remain visible physical loops.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.MASTER_SLAVE_LATCH_TOPOLOGY,
        level=RuleLevel.REQUIRED,
        description="Master/slave registers expose two reciprocal inverter pairs.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.COMPLEMENTARY_TG_MUX_TOPOLOGY,
        level=RuleLevel.REQUIRED,
        description=(
            "Complementary-control transmission gates form atomic 2:1 mux lanes."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.SYMMETRIC_LATCH_TEMPLATE,
        level=RuleLevel.PREFERRED,
        description="Master and slave latches share one translated placement template.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.SYMMETRIC_TG_MUX_LANES,
        level=RuleLevel.PREFERRED,
        description=(
            "Mux lanes sharing data sources reuse one translated placement template."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.SHARED_MUX_DATA_LABELS,
        level=RuleLevel.PREFERRED,
        description=(
            "Parallel mux lanes may reference shared conditioned data with local "
            "same-net labels."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.MUX_SOURCE_INPUT_LABELS,
        level=RuleLevel.PREFERRED,
        description=(
            "Repeated gate-only inputs in a shared mux data core use local labels."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.SEPARATE_DATA_FEEDBACK_LANES,
        level=RuleLevel.PREFERRED,
        description=(
            "The forward D-to-Q data spine stays visually separate from latch "
            "feedback crossings."
        ),
    ),
    DrawingRule(
        rule_id=DrawingRuleId.LOCAL_SUPPLY_SYMBOLS,
        level=RuleLevel.PREFERRED,
        description="Publication schematics use local VDD and ground symbols.",
    ),
    DrawingRule(
        rule_id=DrawingRuleId.TEXT_GRAPHICS_CLEARANCE,
        level=RuleLevel.PREFERRED,
        description=(
            "The tidy stage minimizes overlap between text, symbols, wires, and "
            "presentation stubs."
        ),
    ),
)


IEEE_PUBLICATION_RULES = DrawingRuleSet(
    name="ieee-publication",
    geometry=GeometryProfile(),
    crossing_policy=CrossingPolicy.PLAIN,
    rules=_IEEE_RULES,
)
"""Default compact profile with plain, dot-free publication crossings."""


DIAGNOSTIC_RULES = DrawingRuleSet(
    name="diagnostic",
    geometry=GeometryProfile(motif_pitch=5, parallel_pitch=5),
    crossing_policy=CrossingPolicy.EXPLICIT,
    rules=_IEEE_RULES,
)
"""Debug profile that permits explicit crossings for topology inspection."""


STRICT_NO_CROSSING_RULES = DrawingRuleSet(
    name="strict-no-crossing",
    geometry=GeometryProfile(),
    crossing_policy=CrossingPolicy.FORBID,
    rules=(
        DrawingRule(
            rule_id=DrawingRuleId.NO_PUBLICATION_CROSSINGS,
            level=RuleLevel.REQUIRED,
            description="Reject every different-net crossing.",
        ),
        *(
            rule
            for rule in _IEEE_RULES
            if rule.rule_id != DrawingRuleId.COMPACT_LATCH_FEEDBACK
        ),
    ),
)
"""Optional strict profile for applications that prohibit every crossing."""

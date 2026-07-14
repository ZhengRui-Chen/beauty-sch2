# Semantic visual compiler

The semantic compiler is independent of the historical
`partition → place → route → tidy` orchestrator. It compiles one immutable
`SchematicProblem` through these contracts:

```text
SchematicProblem
  │
  ├─ SemanticRecognizer ──> CircuitVisualIR[]
  │                          overlapping motifs, flow, symmetry, feedback,
  │                          repetition, control incidence, net roles
  │
  ├─ VisualPlanner ───────> VisualProgram[]
  │                          HCHAIN / VSTACK / Mirror / Repeat / Feedback,
  │                          wire / label / backbone / supply / hidden
  │
  ├─ JointSynthesizer ────> RealizedDiagram[]
  │                          position, orientation, port, route, label,
  │                          and reserved-corridor geometry together
  │
  ├─ DiagramEvaluator ────> DiagramEvaluation
  │                          strict lexicographic evidence
  │
  └─ DiagramRepairer ─────> revised VisualProgram[] → synthesize again
```

## Source of truth and ownership

The CDL-derived `SchematicProblem` remains the electrical source of truth.
Semantic motifs are claims, not ownership buckets: a fused input selector may
overlap a local state loop and both may refer to the same transistor. Exact
one-time device ownership is selected only by `AtomNode` leaves in a concrete
`VisualProgram` and is checked before realization.

This distinction is what allows SEDRN-like cells to state simultaneously that:

- one static network selects D/SI and enable/scan conditions;
- that network is the forward half of a local master state loop;
- its input also receives the slave-state outer return.

Forcing these claims into one mutually exclusive partition would discard
information.

## Coordinate-free grammar

The planner determines reading order and representation, but not coordinates.
The current productions include:

- balanced mux columns with vertically repeated leaves and TG stages;
- docked clock/control conditioning outside the data narrative;
- local feedback wrappers around latch bodies;
- a separate outside corridor for inter-stage state return;
- mirrored output branches and repeated bit slices.

Every net presentation is explicit. Data and state paths remain physical;
inverter-generated high-fanout controls may use a short local physical source
plus remote same-name labels; active supplies use local symbols; conventional
bulk-only well ports are hidden without removing them from the electrical IR.

## Joint realization

The baseline realizer recursively measures grammar subtrees, reserves feedback
whitespace, then realizes the whole scene. The existing MOS geometry and A*
code are executor mechanisms, not top-level decision makers. In particular:

- placement is generated from the composition tree;
- feedback seed lanes are routed as connected electrical geometry;
- one net may have both a local and an outer feedback branch;
- route order, control labels, orientation variants, and corridor side form a
  deterministic candidate portfolio.

No `Partition` is fabricated to satisfy legacy validators.

## Primitive interface grammar

Raw CDL terminals are not automatically visual interfaces.  For example, the
PMOS and NMOS gates of a recognized inverter compile to one publication-level
input port with these executable invariants:

- the two gate anchors share one straight common-gate bar;
- a physical input docks only at the arithmetic midpoint of that bar;
- a labelled input has one label at the midpoint, never one label per MOS;
- the midpoint and its outward docking channel are reserved before routing, so
  an unrelated backbone cannot consume the interface whitespace;
- a local rewrite is retained only when partition-free electrical validation
  proves that it introduces no short, terminal crossing, or ambiguous contact.

The evaluator reports `ambiguity.inverter_input_interface` when a candidate
breaks this grammar and applies the penalty before bend count or compactness.
This makes the rule optimizable and observable rather than a renderer-specific
cosmetic adjustment.  The same mechanism is intended to host future static
gate, transmission-gate, and compound-latch interface grammars.

## Verification and selection

`DiagramEvaluation.selection_key` is:

```text
(
  electrical_required_violations,
  semantic_required_violations,
  ambiguity_cost,
  main_flow_cost,
  visual_cost,
  compactness_cost,
  stable_candidate_id,
)
```

Electrical validation checks terminal coverage, physical/label connectivity,
wire legality, and presentation ambiguity against the source problem.
Semantic validation checks exact program ownership, connection encodings,
composition order, monotone main flow, and declared feedback corridors. A
repair is accepted only after complete re-synthesis and re-evaluation.

## Extension points

`VisualAlgorithmRegistry` independently registers recognizers, planners, joint
synthesizers, evaluators, and repairers. `VisualContext` emits immutable events
at semantic, plan, realize, repair, and verify stages. The tagged serialization
API round-trips each artifact and computes a canonical SHA-256 digest.

The current recognizer is topology-only and intentionally contains no cell,
instance, foundry-model, or internal-net-name special cases. Better Boolean
recovery, analog motifs, solver-backed composition, and learned pairwise
residual ranking can be added as plugins without changing the artifact
contracts.

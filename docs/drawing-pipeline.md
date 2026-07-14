# Grid schematic drawing pipeline

## Design boundary

The parsed `Subckt` is always the electrical source of truth. The existing
reduced `SwitchGraph` is useful for motif recognition, but reduction can merge
devices and omit physical metadata. Drawing therefore uses a separate immutable
IR that preserves every original device, model, parameter, and terminal-to-net
binding.

The visual skin is the final boundary. It may change strokes, colors, glyphs,
labels, and debug overlays; it cannot change the grid footprint, pin anchors,
placement, route, or score.

## Flow and state

```text
parse CDL
  │
  ▼
SchematicProblem
  primitives + pins + nets + roles + ports
  │
  ├─ partition ── groups of original primitive IDs
  ├─ place ────── integer centers, orientations, port anchors
  ├─ route ────── orthogonal paths, junctions, labels, hidden pins
  └─ tidy ─────── route simplification and text/graphics clearance
         │
         ├─ independent electrical/aesthetic evaluation
         └─ skin + SVG
```

Before a structural partition, the optional analysis pass derives immutable
macro hints from the original devices: complementary inverters, transmission
gates, and connected residual logic.  It records block coverage, signal
dependencies, feedback SCCs, and deterministic logic depth.  The electrical
primitive list is never reduced or replaced.

Residual complementary-CMOS blocks receive a second, non-destructive topology
view. PMOS and NMOS diffusion terminals are interpreted as graph edges, then
recursively decomposed at connected components and articulation nets into
parallel and series operators. Placement consumes that tree directly: series
devices form a diffusion chain, parallel branches form a bank, and the two
networks share a gate-aligned envelope where possible. Unsupported or
non-series-parallel networks keep the ordinary structural fallback; the CDL IR
and partition membership are unchanged in both cases.

`SchematicState` is frozen and contains tuples rather than mutable graphs. A
later algorithm cannot mutate an earlier checkpoint. `state_to_dict()` writes a
stable schema and `state_from_dict()` reconstructs it without loss.

MOS symbols use integer anchors around a center:

```text
             d or s
                │
        g ──  MOS  ── b
                │
             s or d
```

The orientation set contains rotations and the D4 mirror transforms. Every
transform moves all anchors together; the original terminal-to-net binding
never changes. A transmission gate can therefore put its PMOS gate above and
NMOS gate below while keeping both left/right diffusion nets aligned. Static
CMOS pull-up/down networks remain vertical. Diodes use the same contract.
Coordinates grow rightward and downward.

Routes separate electrical meaning from visual presentation:

- `paths` are physical orthogonal wires;
- `junctions` are same-net electrical contacts and render as solid dots;
- equal `NetLabel.text` values create a checked virtual connection;
- optional `NetLabel.display_text` carries a readable alias such as `S0B`
  without changing the exact CDL net identity used by electrical checks;
- `hidden_terminals` can suppress MOS bulk pins, a polarity-correct bulk-only
  well port, or a port represented by a same-name label;
- a clean different-net X crossing is not a connection; the publication skin
  leaves two plain lines with no dot or overlay, while debug rendering may add
  an explicit white gap.

## Plugin contracts

The public protocols are `Partitioner`, `Placer`, `Router`, and `Tidier`. Each
has a stable `name` and one typed method. A `SchematicPipeline` receives plugin
objects directly; `AlgorithmRegistry` is only the name-to-object boundary used
by configuration and the CLI.

`StageContext` carries a deterministic seed, observer callbacks, the cost
model, and one immutable `DrawingRuleSet`. The same rule object reaches every
stage. Geometry pitch, TG mirroring, center taps, mux-bank labels, bulk-only
well hiding, local supplies, latch feedback, and crossing policy therefore
change through one injection point instead of scattered booleans. Algorithms
can emit candidates during an optimization loop; the pipeline always returns
the selected
input/partition/place/route/tidy boundary snapshots.

The pipeline expands the Cartesian portfolio across all four stages. It does
not greedily discard a placement before discovering whether it can be routed.
Complete candidates are ordered by:

1. number of hard violations;
2. final independently recomputed quality score;
3. accumulated explainable stage cost;
4. stable configuration order.

That ordering is a deterministic baseline, not a claim that visual taste is a
single scalar. `OptimizationResult.candidates` retains every complete result
and its dimension vector/SVG. A human review, pairwise preference model, or
project-specific `AestheticCostModel` may choose a different electrically legal
candidate without weakening any hard check.

One plugin exception or contract violation only discards that branch and is
recorded in `PipelineResult.candidate_failures`. Stage contracts also reject a
plugin that changes the original problem, schema, or any upstream-stage field.

## Baseline algorithms

| Stage | Reference | Optimizing alternative |
|---|---|---|
| partition | `flat` | `connectivity`: weighted signal-net modularity; `structural`: motif-locked macro blocks plus residual logic dependencies; both retain the original primitives |
| place | `cmos-row`: VDD top, PMOS upper row, NMOS lower row, shared gates aligned | `topology`: layered barycentric block ordering, series-parallel diffusion trees, parallel banks across, series chains down, mirrored transmission gates, reciprocal-latch templates, rooted TG-mux trees, and compound motifs; small non-TG feedback SCCs become ordered micro-layers instead of one congested column; dense structural macros reserve extra routing channels; `annealing`: seeded cost search |
| route | `manhattan`: length-first obstacle-aware search | `astar`: bend/crossing-aware multi-source search with unambiguous straight-through crossings; `negotiated`: deterministic fanout/local-first/port order trials plus reversible long-gate-input label actions, all selected legality-first by the independent evaluator; recognized mux trees use a physical data tree and checked remote-control labels |
| tidy | `noop` | `orthogonal`: remove repeated points, cycles, collinear points, and duplicate paths, then minimize text/text, text/symbol, text/wire, and text/stub collisions transactionally |

`AStarRouter` and `ManhattanRouter` expose `use_net_labels` and `hide_bulk`.
Setting both to `False` produces a fully wired diagnostic schematic without
changing the router protocol.

For a structurally recognized DFF, the semantic partition is `clock_phase`,
`input_tg`, `master_latch`, `transfer_tg`, and `slave_latch`. Complementary TG
devices stay atomic. Both latch blocks reuse one translated placement/routing
template, while CK/CKB are produced by a distinct clock-phase block. The DFF
routing template assigns the forward data, state feedback, and complementary
feedback to adjacent but different lanes. Natural feedback crossings remain
inside the latch blocks instead of sharing the external D/Q line.

For a structurally recognized complementary TG-mux bank, partitioning emits
`shared_data_logic` plus one atomic `mux_lane_N` per output. The same recognizer
drives placement and routing, so partition names cannot drift away from the
geometry. Every lane contains its select-phase inverter, two complementary
transmission gates, and output inverter. Lanes reuse one vertical-translation
template; mux state/output nets stay physical, while repeated source inputs,
remote select phases, and shared conditioned data use checked local labels.
Unary conditioning stages before a shared data source are placed and routed as
a compact source chain rather than falling back to depth-only placement.

A multi-level TG network whose diffusion graph is a tree uses the same
topology-first approach. Data-source inverters are ordered by external port,
pass gates occupy successive tree levels, branch centers use monotone physical
spines, and the output inverter sits at the root. Select phases are generated
locally and labelled at remote TG gates, while every data diffusion net stays
physically wired. Complement aliases are derived from inverter-chain parity,
so an anonymous CDL net can render as `S0B` without being electrically renamed.

Generic structural feedback is handled after SCC discovery instead of being
forced into an ordinary acyclic depth. For a small SCC without transmission
gates, every deterministic left-to-right ordering is scored for backward
edges, external-input position, output position, and forward span. The best
ordering becomes a sequence of micro-layers. Larger or TG-rich SCCs retain the
compact block-level layout because expanding them blindly often trades local
congestion for excessive width.

Long primary-input gate buses are also an evaluated action, not a fixed style
rule. The negotiated router first builds a fully wired baseline, then tries
each eligible gate-only input independently and all eligible inputs together.
An action removes only the long boundary lead, emits exact same-net labels at
the port and local gate tree, and preserves physical data/state/feedback
connections. Every variant is independently checked and scored; an illegal or
worse action is automatically discarded. The selected action set is recorded
as the `routing_variant` annotation for diagnosis and regression tests.

The implementation is intentionally a complete baseline rather than a claim
of optimality. KL/spectral partitioning, Euler-path CMOS placement, ILP
placement, negotiated congestion, Steiner refinement, or learned aesthetics
can be added behind the existing protocols.

## Costs and independent validation

Every report contains the raw normalized values, weights, weighted total,
evidence, and hard violations.

| Stage | Soft aesthetic terms | Hard checks |
|---|---|---|
| partition | signal cut, balance, oversize, complementary-motif split, fragmentation | every primitive appears exactly once |
| place | presentation-aware visible-pin HPWL, primary-port lead length, structural-block shape, PMOS/NMOS convention, gate alignment, port side, whitespace, excessive aspect ratio | all devices/ports present; no symbol overlap; ports remain outside the device footprint |
| route | detour, crossing, bends, wire length, cycles, label use, non-gate label substitution | physical plus virtual-label connectivity; legal hidden pins; exact junctions; no ambiguous contacts, shared edges, symbol penetration, floating/dangling geometry, or ports inside the device footprint |
| tidy | route cycles, short doglegs, canvas whitespace, categorized text/graphics collisions, route polish | all routing hard checks are recomputed |

The final evaluator does not trust a score stored by an optimizer. It recomputes
all four reports from the final geometry. If any open, overlap, illegal shared
track, non-orthogonal segment, or symbol penetration exists:

```text
electrical_status = FAIL
score = 0
```

Otherwise, structure, placement, routing, and polish are converted to 0–100
dimension scores and combined geometrically. The soft objective is injected as
an `AestheticCostModel`; custom or learned aesthetics can replace its
components, while core hard legality cannot be overridden.

The aggregate score is therefore suitable for reproducible search and
regression detection, but not as ground truth for taste. In particular, latch
crossings are classified semantically: unrelated crossings are penalized,
compact reciprocal-feedback crossings are allowed, and a separate cost records
whether those crossings collide with the forward data lane. Candidate images
and the four dimension scores remain part of the selection evidence.

The new placement diagnostics intentionally name the geometric cause rather
than only returning a scalar. `port_leads` reports the longest primary-input to
device distances, and `block_shape` reports elongated partition envelopes.
Presentation-aware HPWL excludes nets whose checked local-label policy already
removes the global wire, keeping the placement and routing objectives aligned.

`confidence` is evaluator coverage, not a second beauty score. Recognized
series/parallel and transmission-gate motifs start near 0.96, while recognized
compound motif layouts start at 0.82; fallback placement, cell size, and
incomplete route coverage lower it. This makes a high score on an unfamiliar
compound topology visibly less certain.

## Intermediate artifacts

`write_pipeline_artifacts()` writes:

```text
00-input.json       00-input.svg
01-partition.json   01-partition.svg
02-place.json       02-place.svg
03-route.json       03-route.svg
04-tidy.json        04-tidy.svg
quality.json
run.json
final.svg
```

Input/partition SVGs show diagnostic cards. Placement SVG shows airwires. Route
and tidy SVGs show physical wires, net labels, solid same-net junctions, and
plain different-net crossings without a publication overlay.
The IEEE renderer and tidy evaluator share one logical text geometry model.
The tidier keeps label anchors electrically unchanged, enumerates presentation
directions, and emits each strictly improving collision state through the stage
observer before selecting the clean result.
Each JSON snapshot records its content digest and parent digest, so changing an
upstream algorithm naturally identifies all downstream state that must be
regenerated.

`IeeeSkin` is the default publication view: monochrome 9 pt typography,
double-line MOS gate/channel geometry, PMOS/NMOS source arrows, hidden implicit
bulk leads, hidden bulk-only well ports, local supply symbols, junction dots,
plain crossings, and no editor chrome. Hiding a well is presentation-only: the
well net and every original MOS bulk terminal remain in serialized state.
`ClassicSkin` remains a compatibility alias for the same clean symbol set.
`DebugSkin` adds explicit crossing gaps, colors, the grid, instance names, and
visible terminal anchors.
A custom skin implements `SchematicSkin` and can be selected without rerunning
placement or routing.

## Current scope

- Flat `.SUBCKT` cells only; hierarchical `X` instances are not yet supported.
- Primitive NMOS, PMOS, and diode devices.
- Power/ground inference is conservative and name-based unless custom
  `NetRoleRules` are supplied.
- CDL has no input/output direction contract, so signal port sides use terminal
  usage plus a complementary transmission-gate endpoint heuristic. Ambiguous
  pass-transistor or feedback cells still need a future explicit port-constraint
  input; that addition does not change the four-stage state model.

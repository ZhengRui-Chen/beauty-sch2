# MVP Render Cell Design

**Goal**

Build the first end-to-end schematic rendering path for flat digital standard
cell CDL input. This iteration must render readable, stable SVG output for
`INV`, `NAND2`, `NOR2`, and `TG` without depending on Graphviz skinning.

**Scope**

- Input: flat CDL, `.SUBCKT ... .ENDS`, MOS-focused leaf devices.
- Recognition target: `INV`, `NAND2`, `NOR2`, `TG`.
- Output: deterministic SVG for one selected subckt.
- Fallback: unsupported or unrecognized transistor groups must not crash the
  pipeline; they will be rendered with a residual transistor view.

**Out Of Scope**

- Hierarchical `X...` instances
- Analog devices and RC networks
- Complex global graph layout
- Full custom gate templates beyond the four MVP structures
- Interactive editor, PDF, or schematic database export

## Architecture

The implementation follows the document package's intended pipeline:

```text
CDL
 -> connectivity
 -> switchgraph
 -> reduction
 -> block extraction
 -> draw IR assembly
 -> placement
 -> routing
 -> SVG
```

The current repository already owns the first four stages. This iteration adds
the rendering half while keeping existing parser and recognition assets intact.

## Design Decisions

### 1. Introduce explicit block objects

Rule matches are not sufficient as a rendering boundary. We need stable,
typed objects that retain:

- block type
- covered devices
- external pins
- internal nets
- template selection
- matching score

This makes later placement and routing operate on semantically meaningful units
 instead of raw graph edges.

### 2. Introduce DrawIR as the rendering contract

The graph and the renderer should not share the same object model. The graph is
for electrical understanding; DrawIR is for rendering. DrawIR will carry:

- symbols
- anchors
- rails
- wires
- labels
- canvas dimensions

This keeps SVG as a thin output backend instead of an algorithm layer.

### 3. Template-driven local drawing

The MVP renderer should be template-driven at the block level:

- `INV`: stacked PMOS/NMOS, left input, right output
- `NAND2`: upper PMOS parallel view, lower NMOS series view
- `NOR2`: upper PMOS series view, lower NMOS parallel view
- `TG`: compact PMOS/NMOS pair with left-right data path and short enable pins

Templates define local symbol placement and exposed anchors, but not absolute
cell coordinates.

### 4. Deterministic simple placement

The first placement strategy is rule-based, not general graph layout:

- `VDD` rail fixed at top
- `VSS` rail fixed at bottom
- primary data flow arranged left-to-right
- ports prefer left for inputs and right for outputs
- blocks sorted deterministically by role and connected output net

This sacrifices generality to get stable, human-readable output quickly.

### 5. Orthogonal routing only

Routing stays minimal in this iteration:

- rails are straight
- internal and inter-block nets use axis-aligned polylines
- junctions are explicit
- labels only for ports and important nets

No obstacle search or advanced channel routing is attempted in MVP.

### 6. Residual rendering is required

If only part of a subckt is recognized, the renderer must still succeed.
Residual devices will be assembled into a fallback block and rendered with a
simple transistor layout that preserves readability over compactness.

## Module Plan

The new modules live under `beauty_sch/schematic/`:

- `blocks.py`
  - Block data classes
  - rule-library-backed candidate extraction
  - greedy conflict resolution
  - residual block generation
- `draw_ir.py`
  - symbols, anchors, wires, junctions, rails, draw cell container
- `templates.py`
  - local templates for `INV`, `NAND2`, `NOR2`, `TG`, residual fallback
- `assemble.py`
  - convert blocks and templates into local DrawIR fragments
- `place.py`
  - assign absolute coordinates and rails
- `route.py`
  - build wire polylines and junctions
- `svg.py`
  - convert DrawIR into SVG markup

Minimal CLI changes will extend `main.py` with a `render-cell` mode while
keeping the current analysis behavior intact.

## Data Model

### Block layer

Planned core objects:

- `BlockPin`
  - semantic name
  - connected net
  - side hint
  - order hint
- `BlockCandidate`
  - block type
  - covered devices
  - pins
  - score
  - template name
- `Block`
  - selected candidate or residual block promoted into stable output form

### DrawIR layer

Planned core objects:

- `PinAnchor`
- `Symbol`
- `WireSegment`
- `Wire`
- `Junction`
- `Rail`
- `DrawCell`

All objects remain typed dataclasses with explicit coordinates and labels.

## Recognition Strategy

Recognition is staged:

1. Build reduced switchgraph from existing pipeline.
2. Generate candidates for `INV`, `NAND2`, `NOR2`, `TG`.
3. Score candidates.
4. Select non-overlapping candidates greedily.
5. Convert uncovered devices into residual blocks.

MVP deliberately does not attempt composite-gate recognition like `AND2`,
`OR2`, or `MUX2`.

## Rendering Strategy

Rendering is also staged:

1. Assemble each selected block into a local fragment.
2. Place fragments in a deterministic row-like structure.
3. Add top and bottom rails.
4. Route ports and inter-block nets with orthogonal wires.
5. Serialize to SVG.

The renderer prioritizes determinism and legibility over compactness.

## CLI Surface

Add a new CLI entry path:

```bash
uv run python main.py render-cell demo.cdl \
  --mapping tests/fixtures/cdl/mapping/example_mapping.py \
  --subckt AND2_X4 \
  --svg-out out.svg
```

Expected behavior:

- parse the selected subckt
- run recognition and render pipeline
- write SVG
- optionally write debug JSON for block selection and DrawIR state

## Testing Strategy

This iteration needs four test layers:

1. structure tests
   - block extraction for `INV`, `NAND2`, `NOR2`, `TG`
2. data-model tests
   - Block and DrawIR objects preserve expected pins and geometry metadata
3. SVG snapshot tests
   - normalized SVG text snapshot for deterministic output
4. CLI tests
   - `render-cell` produces output file and exits cleanly

Fixtures should reuse existing CDL samples first, and add compact TG-specific
fixtures if needed.

## Acceptance Criteria

This iteration is done when all of the following are true:

- `render-cell` exists and writes SVG
- `INV`, `NAND2`, `NOR2`, and `TG` are extracted into blocks
- the four block types use dedicated templates
- residual devices do not crash rendering
- generated SVG is deterministic across repeated runs
- local quality gates pass:
  - `uv run ruff format .`
  - `uv run ruff check .`
  - `uv run mypy .`
  - `uv run pytest`

## Risks And Mitigations

- Risk: block extraction and rendering get tightly coupled
  - Mitigation: keep Block and DrawIR separate modules
- Risk: routing grows into a complex layout problem
  - Mitigation: first iteration only supports axis-aligned, low-density routing
- Risk: CLI refactor breaks current analysis usage
  - Mitigation: add `render-cell` as additive behavior, keep existing path
- Risk: TG fixtures are underrepresented
  - Mitigation: add a minimal explicit TG test fixture and one integration test

## Iteration Boundary

This design intentionally stops after the first closed loop. The next iteration
can extend recognition and templates to:

- `NAND3`
- `NOR3`
- `BUF`
- `AND2` / `OR2` as composite layouts
- more compact residual rendering

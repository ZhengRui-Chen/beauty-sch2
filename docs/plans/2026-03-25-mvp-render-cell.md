# MVP Render Cell Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the first MVP rendering pipeline that converts a selected flat CDL subckt into deterministic SVG for `INV`, `NAND2`, `NOR2`, and `TG`.

**Architecture:** Keep the existing parser and switchgraph pipeline intact, then add a new rendering half: Block extraction, DrawIR assembly, deterministic placement, orthogonal routing, and SVG serialization. Add this as an additive `render-cell` CLI flow so current analysis behavior keeps working.

**Tech Stack:** Python 3.12, dataclasses, pathlib, existing CDL/schematic modules, `uv`, `pytest`, `ruff`, `mypy`

---

### Task 1: Create Block Data Model

**Files:**
- Create: `beauty_sch/schematic/blocks.py`
- Modify: `beauty_sch/schematic/__init__.py`
- Test: `tests/test_blocks.py`

**Step 1: Write the failing test**

Add tests that construct `BlockPin`, `BlockCandidate`, and `Block`, then assert:

- pin fields are preserved
- device coverage is immutable and ordered
- invalid empty ids or types raise `ValueError`

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_blocks.py -v`
Expected: FAIL because `beauty_sch.schematic.blocks` does not exist

**Step 3: Write minimal implementation**

Implement typed dataclasses for:

- `BlockPin`
- `BlockCandidate`
- `Block`

Add basic validation helpers and export them from `beauty_sch/schematic/__init__.py`.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_blocks.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/blocks.py beauty_sch/schematic/__init__.py tests/test_blocks.py
git commit -m "feat: add schematic block data model"
```

### Task 2: Add Block Extraction For MVP Rules

**Files:**
- Modify: `beauty_sch/schematic/blocks.py`
- Test: `tests/test_block_extraction.py`
- Test data: `tests/fixtures/cdl/valid/generic_cells__tg_x1.cdl`

**Step 1: Write the failing test**

Add extraction tests that build reduced switchgraphs and assert block extraction
returns:

- one `INV` block for a simple inverter
- one `NAND2` block for a 2-input NAND
- one `NOR2` block for a 2-input NOR
- one `TG` block for a transmission gate fixture
- one residual block when devices remain uncovered

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_block_extraction.py -v`
Expected: FAIL because extraction helpers are missing

**Step 3: Write minimal implementation**

In `blocks.py`:

- define MVP rule library
- map `RuleMatch` into `BlockCandidate`
- score candidates deterministically
- select non-overlapping matches greedily
- create residual blocks from uncovered device instances

Add a minimal TG CDL fixture if no existing sample cleanly isolates one TG.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_block_extraction.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/blocks.py tests/test_block_extraction.py tests/fixtures/cdl/valid/generic_cells__tg_x1.cdl
git commit -m "feat: extract mvp schematic blocks"
```

### Task 3: Create DrawIR Data Model

**Files:**
- Create: `beauty_sch/schematic/draw_ir.py`
- Modify: `beauty_sch/schematic/__init__.py`
- Test: `tests/test_draw_ir.py`

**Step 1: Write the failing test**

Add tests that create `DrawCell`, `Symbol`, `PinAnchor`, `Wire`, `WireSegment`,
`Junction`, and `Rail`, then assert:

- geometry values are retained
- symbol anchors remain ordered
- draw cell defaults start empty

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_draw_ir.py -v`
Expected: FAIL because `draw_ir.py` does not exist

**Step 3: Write minimal implementation**

Create typed dataclasses for the DrawIR layer and export them from
`beauty_sch/schematic/__init__.py`.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_draw_ir.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/draw_ir.py beauty_sch/schematic/__init__.py tests/test_draw_ir.py
git commit -m "feat: add draw ir primitives"
```

### Task 4: Implement MVP Templates

**Files:**
- Create: `beauty_sch/schematic/templates.py`
- Test: `tests/test_templates.py`

**Step 1: Write the failing test**

Add template tests asserting:

- `INV`, `NAND2`, `NOR2`, and `TG` templates return fragments with anchors
- expected external pin names exist
- template dimensions are deterministic

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_templates.py -v`
Expected: FAIL because template functions are missing

**Step 3: Write minimal implementation**

Create template builders that return local DrawIR fragments for:

- inverter
- nand2
- nor2
- transmission gate
- residual fallback

Keep coordinates local and deterministic.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_templates.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/templates.py tests/test_templates.py
git commit -m "feat: add mvp schematic templates"
```

### Task 5: Assemble Blocks Into Local DrawIR Fragments

**Files:**
- Create: `beauty_sch/schematic/assemble.py`
- Test: `tests/test_assemble.py`

**Step 1: Write the failing test**

Add tests that pass selected blocks into the assembler and assert:

- each block maps to exactly one local fragment
- fragment anchors expose the block pins
- unsupported block types fall back to residual template

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_assemble.py -v`
Expected: FAIL because the assembler does not exist

**Step 3: Write minimal implementation**

Create assembly helpers that:

- choose the template by block type
- apply pin-to-anchor mapping
- preserve block ids for later placement and debug output

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_assemble.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/assemble.py tests/test_assemble.py
git commit -m "feat: assemble blocks into draw fragments"
```

### Task 6: Add Deterministic Placement

**Files:**
- Create: `beauty_sch/schematic/place.py`
- Test: `tests/test_place.py`

**Step 1: Write the failing test**

Add tests that place multiple fragments and assert:

- `VDD` rail is above all symbols
- `VSS` rail is below all symbols
- blocks are positioned left-to-right deterministically
- repeated placement produces identical coordinates

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_place.py -v`
Expected: FAIL because placement code is missing

**Step 3: Write minimal implementation**

Implement a simple placement pass that:

- computes canvas size
- lays out fragments in one horizontal row
- reserves top and bottom rails
- keeps stable spacing between blocks

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_place.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/place.py tests/test_place.py
git commit -m "feat: add deterministic schematic placement"
```

### Task 7: Add Orthogonal Routing

**Files:**
- Create: `beauty_sch/schematic/route.py`
- Test: `tests/test_route.py`

**Step 1: Write the failing test**

Add tests that route a placed cell and assert:

- rails connect to transistor power anchors
- inter-block nets become axis-aligned segments
- junctions are emitted for branches
- routing is deterministic across repeated runs

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_route.py -v`
Expected: FAIL because routing code is missing

**Step 3: Write minimal implementation**

Implement a simple router that:

- connects anchors to rails directly where possible
- uses one or two bends for signal nets
- emits `Wire` and `Junction` objects
- labels ports and selected nets

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_route.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/route.py tests/test_route.py
git commit -m "feat: add orthogonal schematic routing"
```

### Task 8: Add SVG Backend

**Files:**
- Create: `beauty_sch/schematic/svg.py`
- Test: `tests/test_svg.py`

**Step 1: Write the failing test**

Add SVG tests asserting:

- SVG output contains `<svg`
- expected labels and line primitives are present
- normalized output for a fixed DrawIR input matches a snapshot string

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_svg.py -v`
Expected: FAIL because SVG serialization is missing

**Step 3: Write minimal implementation**

Create SVG serialization helpers that draw:

- rails
- wires
- junctions
- text labels
- simple transistor and block symbols

Keep serialization deterministic by sorting stable output sections.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_svg.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/svg.py tests/test_svg.py
git commit -m "feat: add svg schematic backend"
```

### Task 9: Integrate End-To-End Render Pipeline

**Files:**
- Modify: `beauty_sch/schematic/__init__.py`
- Test: `tests/test_render_pipeline.py`

**Step 1: Write the failing test**

Add an integration test that takes a fixture subckt through:

- switchgraph build
- reduction
- block extraction
- assembly
- placement
- routing
- SVG generation

Assert the pipeline completes and includes expected labels.

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_render_pipeline.py -v`
Expected: FAIL because one or more pipeline entry points are missing

**Step 3: Write minimal implementation**

Add a public pipeline helper that connects the new modules in order and returns:

- selected blocks
- draw cell
- SVG text

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_render_pipeline.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add beauty_sch/schematic/__init__.py tests/test_render_pipeline.py
git commit -m "feat: add end-to-end render pipeline"
```

### Task 10: Add `render-cell` CLI

**Files:**
- Modify: `main.py`
- Test: `tests/test_main.py`

**Step 1: Write the failing test**

Extend CLI tests to assert:

- `render-cell` accepts CDL path, mapping, subckt, and `--svg-out`
- command exits `0`
- SVG file is written

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_main.py -v`
Expected: FAIL because the command path does not exist

**Step 3: Write minimal implementation**

Extend `main.py` with an additive `render-cell` mode that:

- loads mapping
- selects subckt
- invokes the render pipeline
- writes SVG
- optionally writes debug JSON later if useful

Keep current analysis CLI behavior unchanged.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_main.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add render-cell cli command"
```

### Task 11: Add Integration Fixtures And SVG Snapshots

**Files:**
- Modify: `tests/fixtures/cdl/valid/generic_cells__and2_x4.cdl`
- Create: `tests/fixtures/svg/`
- Test: `tests/test_svg_snapshots.py`

**Step 1: Write the failing test**

Add snapshot tests for rendered SVG of:

- simple inverter
- nand2
- nor2
- tg fixture

Compare normalized SVG text against checked-in snapshots.

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_svg_snapshots.py -v`
Expected: FAIL because snapshots and normalization helpers are missing

**Step 3: Write minimal implementation**

Add snapshot fixtures and normalization helpers that ignore irrelevant whitespace
but keep ordering-sensitive geometry content intact.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_svg_snapshots.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/fixtures/svg tests/test_svg_snapshots.py
git commit -m "test: add svg rendering snapshots"
```

### Task 12: Run Full Quality Gates

**Files:**
- Modify: any files required by lint, type, or test fixes

**Step 1: Run formatter**

Run: `uv run ruff format .`
Expected: formatting completes successfully

**Step 2: Run linter**

Run: `uv run ruff check .`
Expected: no violations

**Step 3: Run type checker**

Run: `uv run mypy .`
Expected: success with no type errors

**Step 4: Run full test suite**

Run: `uv run pytest`
Expected: all tests pass

**Step 5: Commit**

```bash
git add .
git commit -m "chore: validate mvp render-cell pipeline"
```

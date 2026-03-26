# Orthogonal Conflict Routing Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add conservative obstacle-aware orthogonal routing that prefers clean direct paths, allows only short detours, and degrades crowded signal nets into `stub + label`.

**Architecture:** The implementation stays centered in `beauty_sch/schematic/route.py`. Tests first define expected routing behavior for detours, degradation, and pin-anchor exemptions. The router then collects symbol keep-outs, generates a fixed candidate set, scores each candidate deterministically, and emits either a full route or a degraded `stub + label` result using the existing draw IR.

**Tech Stack:** Python 3.12, pytest, mypy, ruff, existing `draw_ir`, placement, and SVG serialization code.

---

### Task 1: Add failing tests for two-anchor reroute behavior

**Files:**
- Modify: `tests/test_route.py`
- Test: `tests/test_route.py`

**Step 1: Write the failing test**

Add a focused test that constructs a placement where the default orthogonal route crosses a symbol keep-out, but a short outer detour remains legal. Assert that:

- the emitted route for the signal net is orthogonal,
- the chosen segments avoid the conflicting central path,
- the route is not degraded to a label-only fallback.

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_route.py::test_route_prefers_short_detour_over_conflicting_l_route -v`

Expected: FAIL because the current router still picks the naive route.

**Step 3: Write minimal implementation**

Do not implement the full router yet. Only confirm the test expresses the exact path shape or the exact avoided conflict signature needed for the later route selection logic.

**Step 4: Run test to verify it still fails correctly**

Run: `uv run pytest tests/test_route.py::test_route_prefers_short_detour_over_conflicting_l_route -v`

Expected: FAIL with an assertion showing that the current route still overlaps the blocked area or uses the wrong segments.

**Step 5: Commit**

```bash
git add tests/test_route.py
git commit -m "test: cover short detour routing preference"
```

### Task 2: Add failing tests for degraded fallback and pin exemptions

**Files:**
- Modify: `tests/test_route.py`
- Test: `tests/test_route.py`

**Step 1: Write the failing tests**

Add two tests:

- a crowded two-anchor case where every candidate should degrade to `stub + label`,
- a pin-exemption case showing that landing on an anchor and leaving by the first escape stub does not count as a conflict.

Assert for degradation:

- the wire has a label,
- only short stub segments remain,
- there is no long segment spanning the congested area.

Assert for pin exemption:

- the route remains a normal connected route,
- it is not incorrectly degraded.

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_route.py::test_route_degrades_to_stub_and_label_when_detours_are_ugly tests/test_route.py::test_route_allows_direct_pin_connection_without_conflict -v`

Expected: FAIL because the router has no obstacle scoring or exemption model.

**Step 3: Write minimal implementation**

Keep the tests narrow and deterministic. Prefer assertions on segment coordinates, label presence, and degraded route length rather than broad visual assumptions.

**Step 4: Run tests to verify they still fail correctly**

Run: `uv run pytest tests/test_route.py::test_route_degrades_to_stub_and_label_when_detours_are_ugly tests/test_route.py::test_route_allows_direct_pin_connection_without_conflict -v`

Expected: FAIL with route-shape mismatches, not test fixture errors.

**Step 5: Commit**

```bash
git add tests/test_route.py
git commit -m "test: cover route fallback and pin exemption"
```

### Task 3: Add failing branch-net degradation test

**Files:**
- Modify: `tests/test_route.py`
- Test: `tests/test_route.py`

**Step 1: Write the failing test**

Add a branch-net test where the current hub route must cross a blocked region. Assert that:

- the branch net degrades to stubs plus a label,
- no junction is emitted for that net,
- no segment crosses the blocked region.

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_route.py::test_route_degrades_branch_net_and_drops_junction_when_conflicted -v`

Expected: FAIL because the current router always emits the branch hub and junction.

**Step 3: Write minimal implementation**

Refine the assertions so the test checks the actual degraded behavior expected from the final router, not a vague absence of the old behavior.

**Step 4: Run test to verify it still fails correctly**

Run: `uv run pytest tests/test_route.py::test_route_degrades_branch_net_and_drops_junction_when_conflicted -v`

Expected: FAIL with a branch-route mismatch.

**Step 5: Commit**

```bash
git add tests/test_route.py
git commit -m "test: cover branch route degradation"
```

### Task 4: Implement keep-out collection and candidate scoring

**Files:**
- Modify: `beauty_sch/schematic/route.py`
- Test: `tests/test_route.py`

**Step 1: Write the failing test**

Use the previously added route tests as the active red state. Do not add more tests in this step.

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_route.py -v`

Expected: FAIL on the new routing tests.

**Step 3: Write minimal implementation**

In `beauty_sch/schematic/route.py`:

- collect absolute symbol keep-out boxes from placed symbols,
- add a small keep-out margin constant,
- model anchor escape exemptions,
- generate deterministic two-anchor candidates,
- score candidates by body conflict, light conflict, length, and bend count,
- keep detours conservative with a maximum detour factor and bend cap.

Keep helper functions small and typed. Preserve existing power-rail routing behavior.

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_route.py -v`

Expected: PASS for the new reroute, degradation, and exemption cases, while existing route tests remain green.

**Step 5: Commit**

```bash
git add beauty_sch/schematic/route.py tests/test_route.py
git commit -m "feat: add conservative conflict-aware routing"
```

### Task 5: Implement degraded branch behavior and serializer polish

**Files:**
- Modify: `beauty_sch/schematic/route.py`
- Modify: `beauty_sch/schematic/svg.py`
- Modify: `tests/test_route.py`
- Modify: `tests/test_svg.py`

**Step 1: Write the failing test**

If serializer changes are needed, add a focused SVG test for degraded net label placement stability. Keep this test minimal and independent from full-cell snapshots.

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_route.py::test_route_degrades_branch_net_and_drops_junction_when_conflicted tests/test_svg.py -v`

Expected: FAIL if serializer polish is needed; otherwise only the branch-net routing test should drive the remaining work.

**Step 3: Write minimal implementation**

Finish degraded branch handling in `route.py` and adjust `svg.py` only if the current label anchor produces unstable or obviously poor output for stub-only nets.

Do not add new IR types unless the existing `Wire.label` mechanism proves insufficient.

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_route.py tests/test_svg.py -v`

Expected: PASS.

**Step 5: Commit**

```bash
git add beauty_sch/schematic/route.py beauty_sch/schematic/svg.py tests/test_route.py tests/test_svg.py
git commit -m "feat: degrade conflicted nets to stub labels"
```

### Task 6: Run full project verification

**Files:**
- Modify: `beauty_sch/schematic/route.py`
- Modify: `beauty_sch/schematic/svg.py`
- Modify: `tests/test_route.py`
- Modify: `tests/test_svg.py`

**Step 1: Write the failing test**

No new test. This task is verification only.

**Step 2: Run checks**

Run:

```bash
uv run ruff format beauty_sch/schematic/route.py tests/test_route.py tests/test_svg.py beauty_sch/schematic/svg.py
uv run ruff check .
uv run mypy .
uv run pytest
```

Expected:

- formatting produces no unexpected changes after review,
- lint passes,
- type check passes,
- full test suite passes.

**Step 3: Write minimal implementation**

Fix only issues found by the quality gates. Do not expand scope.

**Step 4: Run checks again**

Run the same commands until all pass cleanly.

**Step 5: Commit**

```bash
git add beauty_sch/schematic/route.py beauty_sch/schematic/svg.py tests/test_route.py tests/test_svg.py
git commit -m "chore: verify conflict-aware routing changes"
```

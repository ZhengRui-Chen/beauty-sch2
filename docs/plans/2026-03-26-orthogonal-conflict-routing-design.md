# Orthogonal Conflict Routing Design

**Goal:** Add a conservative orthogonal router that prefers clean direct routes, allows only short detours, and degrades crowded signal nets into `stub + label` instead of drawing wires through device symbols.

## Problem

The current router in `beauty_sch/schematic/route.py` only knows how to:

- connect aligned anchors directly,
- connect two anchors with a single orthogonal bend,
- connect branch nets with a simple hub.

This is deterministic, but it has no obstacle awareness. As a result, global routes can pass through MOS symbols even when local template wiring is already clean. The problem is most visible on dense small cells such as `NOR2`.

## Non-Goals

- No general maze router.
- No arbitrary graph search.
- No new draw IR primitives unless the current `Wire` and `Wire.label` model proves insufficient.
- No attempt to make every crowded net fully connected visually.

## Router Definition

This feature is an orthogonal routing system with conflict detection:

1. Generate a small fixed set of orthogonal candidate paths.
2. Score candidates against symbol keep-out regions.
3. Prefer short clean routes.
4. If all candidates are too ugly or too conflicted, degrade to `stub + label`.

The router is intentionally conservative:

- direct route is preferred,
- only short detours are allowed,
- ugly detours are rejected,
- label fallback is preferred over visually noisy routing.

## Keep-Out Model

Signal routing will treat placed symbols as obstacles.

For each symbol in each placed block:

- compute its absolute bounding box,
- expand the box by a small keep-out margin,
- use the expanded box for conflict checks.

Rails are not obstacles in this iteration.

## Pin Connection Exemptions

Direct pin connection is legal and must not be classified as a conflict.

The checker must exempt:

- a segment endpoint landing on a pin anchor,
- the first short escape segment leaving a pin anchor,
- routes that leave from the correct anchor side and only conflict inside the exempt escape region.

Only the portion of a route that continues into a symbol keep-out after leaving the anchor escape region counts as a conflict.

## Candidate Generation

### Two-anchor nets

Generate a small deterministic candidate set:

1. direct segment if aligned,
2. `x-first` single-bend route,
3. `y-first` single-bend route,
4. short outer detours using fixed routing lines just outside the relevant symbol keep-outs.

Detours are capped:

- at most 2 extra bends beyond the basic `L` route,
- total length no more than 1.5x the shortest basic orthogonal route.

If a detour exceeds those limits, it is rejected before scoring.

### Branch nets

Keep the current hub-based branching strategy for candidate generation.

Branch nets do not gain complex obstacle-aware search in this iteration. They only gain:

- keep-out scoring,
- conservative fallback to `stub + label`.

If a branch net degrades, the router must remove the hub junction and emit only pin stubs plus a single label-bearing wire for the net.

## Scoring

Candidate ordering is deterministic and uses this priority:

1. body-conflict score,
2. light-conflict score,
3. total Manhattan length,
4. bend count,
5. stable candidate generation order.

Conflict meaning:

- body conflict: a segment passes through a symbol keep-out beyond anchor exemptions,
- light conflict: a segment touches or grazes a margin region in a way that is not a direct body crossing but is still visually poor.

Conservative acceptance rule:

- if a candidate has clear body conflict, it should almost always lose,
- if all candidates are body-conflicted or visually excessive, degrade to `stub + label`.

## Output Representation

No new draw IR types are required.

- full route: use normal `Wire.segments`,
- degraded route: emit short stub segments on the affected anchors and keep `Wire.label = net`,
- branch degradation: emit no `Junction`.

This keeps the implementation localized to routing and allows SVG serialization to keep using the existing `Wire.label` rendering path.

## Expected Visual Behavior

- Clean direct routes remain unchanged.
- Short clean detours are allowed when they avoid device overlap.
- Long or awkward detours are intentionally avoided.
- In crowded cases, the schematic shows short, readable stubs with a net label rather than a tangled path.

## Testing Strategy

Add focused tests covering:

- a two-anchor net where a detour is selected over a conflicting `L` route,
- a two-anchor net where all candidates degrade to `stub + label`,
- pin-anchor exemption behavior,
- a branch net that drops the junction and degrades,
- SVG label stability if degraded placement needs serializer adjustment.

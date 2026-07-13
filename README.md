# beauty-sch

A Python toolkit that turns a flat CDL/SPICE standard cell into an explainable,
grid-based schematic.  The drawing path is an EDA-style flow:

```text
CDL → partition → place → route → tidy → skin/SVG
```

Every stage is a typed plugin.  The state is immutable and serializable, every
stage has an explicit cost breakdown, and electrical correctness is evaluated
independently from visual quality.

## Quick start

Generate the final SVG and all intermediate states:

```bash
uv run python main.py \
  tests/fixtures/cdl/valid/pipeline_nand2_x1.cdl \
  --pipeline-dir artifacts/nand2 \
  --schematic-svg artifacts/nand2.svg
```

`artifacts/nand2/` contains paired JSON/SVG checkpoints for input, partition,
place, route, and tidy, plus `quality.json`, `run.json`, and `final.svg`.

Algorithms can be selected or compared from the CLI. Repeating a stage option
creates a legality-first candidate portfolio:

```bash
uv run python main.py tests/fixtures/cdl/valid/pipeline_nor2_x1.cdl \
  --pipeline-dir artifacts/nor2 \
  --partitioner flat --partitioner connectivity \
  --placer cmos-row --placer annealing \
  --router manhattan --router astar \
  --tidier noop --tidier orthogonal \
  --seed 7
```

The Python API supports direct dependency injection for algorithms, costs, and
the executable drawing-rule profile:

```python
from beauty_sch.drawing import IEEE_PUBLICATION_RULES, PipelineConfig, draw_subckt

result = draw_subckt(
    subckt,
    config=PipelineConfig(
        partitioners=("connectivity",),
        placers=("topology", "annealing", "cmos-row"),
        routers=("astar", "manhattan"),
        tidiers=("orthogonal",),
        seed=7,
    ),
    rules=IEEE_PUBLICATION_RULES,
)

assert result.quality.electrical_status == "PASS"
print(result.quality.score, result.quality.grade)
```

The scalar score is a reproducible diagnostic, not an oracle for beauty. Keep
the four dimension scores and candidate SVGs when comparing algorithms; an
explicit human or learned pairwise preference may select a legal candidate
that the default weighted score ranks second.

The default `ieee` skin is monochrome publication line art. Its MOS glyphs use
the double-line gate/channel and directional source arrows found in
transistor-level IC papers; real junctions are solid dots and different-net
crossings remain plain line intersections without a dot or white-gap overlay.
Crossings add aesthetic cost but are deliberately allowed for compact
cross-coupled latch feedback. Recognized DFFs place their forward data,
state-feedback, and complement wiring on distinct adjacent lanes, so latch
crossings do not share the D/Q row. Aligned logic inputs and data/state nets remain
physical wires; a non-aligned remote gate sink may use one checked label. Local
pass-gate controls and complementary clocks may also use checked labels. MOS
bulk pins are hidden when their connection is implicit, and supply-connected
devices use local publication-style VDD/ground symbols.
The debug skin exposes the grid, device names, rotations, and every visible
anchor:

```bash
uv run python main.py tests/fixtures/cdl/valid/pipeline_tg_x1.cdl \
  --schematic-svg artifacts/tg-debug.svg --skin debug
```

Use `--wire-all --show-bulk` when a fully explicit connectivity/debug drawing
is preferable to the clean default presentation.

See [the drawing pipeline design](docs/drawing-pipeline.md) for the IR,
algorithm, cost, plugin, snapshot, and skin contracts.

## Open Source Notes

- License: MIT. See `LICENSE`.
- Public CI and default local test runs do not require proprietary PDK/library
  fixtures.
- Tests that depend on licensed or internal CDL/SPICE data are opt-in via
  `BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES=1`.

## Development

- Guidelines: `CONTRIBUTING.md`
- Quality gates:
  - `uv run ruff format .`
  - `uv run ruff check .`
  - `uv run mypy .`
  - `uv run pytest`

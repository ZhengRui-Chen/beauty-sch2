## CDL fixtures

Directory layout:
- `valid/`: CDL netlists expected to parse successfully.
- `invalid/`: CDL netlists expected to fail parsing (raise an exception).
- `golden/`: Optional expected outputs (e.g. JSON snapshots) for regression tests.
- `mapping/`: Device mapping inputs (e.g. model -> kind) used by the parser.

Committed fixtures under `valid/` are synthetic and safe to publish:
- Neutral cell/library names only.
- Handwritten topologies for parser/schematic tests.
- Device sizes use arbitrary, non-process-specific values.

Local/private fixtures (not tracked by git):
- `local_sources/`: Place IP-sensitive netlists here (`.cdl`/`.spi` are treated the same).
- `local_subckts/`: Generated per-subckt outputs (flat directory).

Private-fixture tests are disabled by default. To enable them locally:
- `BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES=1 uv run pytest`

Helper script:
- `uv run python scripts/split_subckts.py --out-dir tests/fixtures/cdl/local_subckts tests/fixtures/cdl/local_sources/<file>.cdl --overwrite`

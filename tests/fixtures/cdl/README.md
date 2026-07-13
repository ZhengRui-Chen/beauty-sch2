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
- `pipeline_inv_x1`, `pipeline_nand2_x1`, `pipeline_nor2_x1`,
  `pipeline_tg_x1`, `pipeline_body_bias_inv`, `pipeline_explicit_body_inv`,
  `pipeline_separate_well_inv`, `pipeline_dual_tg_mux_x1`,
  `pipeline_conditioned_dual_tg_mux_x1`, and `pipeline_diode_x1` are small,
  manually
  inspectable drawing-flow fixtures. The body-bias cells verify that signal,
  opposite-rail, and debug-requested well bulks remain explicit, while the IEEE
  profile hides a polarity-correct bulk-only well without changing its net.
  The dual-mux cell verifies topology-only bank recognition, atomic semantic
  partitions, translated lane templates, recursive source conditioning, and
  checked shared-net labels. The diode cell exercises non-MOS placement,
  rotation-ready anchors, and port legalization.

Local/private fixtures (not tracked by git):
- `local_sources/`: Place IP-sensitive netlists here (`.cdl`/`.spi` are treated the same).
- `local_subckts/`: Generated per-subckt outputs (flat directory).

Private-fixture tests are disabled by default. To enable them locally:
- `BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES=1 uv run pytest`

Helper script:
- `uv run python scripts/split_subckts.py --out-dir tests/fixtures/cdl/local_subckts tests/fixtures/cdl/local_sources/<file>.cdl --overwrite`

# beauty-sch

A Python toolkit for parsing CDL/SPICE netlists and deriving schematic-oriented
graph representations.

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

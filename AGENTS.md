# Project Guidelines (for humans & agents)

## Baseline

- **Python**: follow `.python-version` (currently 3.12). Keep `pyproject.toml` in sync.
- **Dependency management**: use `uv` (`uv lock`, `uv sync`); avoid ad-hoc `pip install`.
- **Code style**: `ruff format` for formatting; `ruff check` for linting.
- **Typing**: type hints are required for all new/modified code.

## Coding Rules

- **Type hints**
  - All functions/methods must have annotations for params and return types.
  - Prefer built-in generics: `list[str]`, `dict[str, int]`, `set[int]` (not `List[str]`).
  - Avoid `Any`; if unavoidable, isolate it and document why.
  - Use `| None` instead of `Optional[...]` (Python 3.10+).
- **API boundaries**
  - Keep I/O (files/network/CLI) at the edges; keep core logic pure/testable.
  - Prefer `pathlib.Path` over raw string paths.
- **Errors**
  - Raise specific exceptions; don’t swallow exceptions silently.
  - Use `logging` for non-trivial apps (avoid `print` outside tiny scripts/CLI).
- **Naming**
  - Modules/functions/variables: `snake_case`; classes: `PascalCase`; constants: `UPPER_SNAKE_CASE`.
- **Docs**
  - Public modules/classes/functions should have docstrings.
  - Prefer short, example-driven docstrings over long prose.

## Quality Gates (local)

- Format: `uv run ruff format .`
- Lint: `uv run ruff check .`
- Typecheck: `uv run mypy .`
- Tests: `uv run pytest`


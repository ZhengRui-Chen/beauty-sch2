# Contributing / 项目准则

## 目标

本项目遵循现代 Python 开发范式：类型提示、自动格式化、静态检查与可测试性优先。

## 必须遵守

- **类型提示**：所有新增/修改的函数都要写完整的参数与返回值类型（`def f(x: int) -> str:`）。
- **格式化与 lint**：使用 `ruff`；不要手动“对齐空格”或引入风格争议。
- **依赖管理**：使用 `uv`；依赖变更要更新 `uv.lock`。
- **可测试性**：尽量把 I/O 放在边缘，核心逻辑做成可单测的纯函数/小模块。

## 推荐约定

- 使用 `pathlib.Path` 处理路径；使用 `logging` 替代复杂 `print`。
- 避免 `Any`；如果必须使用，尽量把范围限制在边界层并写清原因。
- 优先使用 `list[str]` / `dict[str, int]` / `X | None` 等现代语法。
- 私有/受限工艺数据不得提交；依赖这类数据的测试必须显式 gated。

## git 提交
- 使用标签 [fix] [feature] [refactor] 等
- 简短

## 本地检查命令

- `uv run ruff format .`
- `uv run ruff check .`
- `uv run mypy .`
- `uv run pytest`

## 私有 Fixture

- 默认情况下，不运行依赖私有 CDL/SPICE 的测试。
- 如需在本地验证这些测试，显式设置
  `BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES=1`。
- `tests/fixtures/cdl/local_sources/` 和
  `tests/fixtures/cdl/local_subckts/` 仅用于本地受限数据，禁止提交。

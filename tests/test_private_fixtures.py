from __future__ import annotations

from pathlib import Path

import pytest

from tests.private_fixtures import require_private_fixture


def test_require_private_fixture_skips_when_not_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES", raising=False)

    with pytest.raises(pytest.skip.Exception, match="private fixture"):
        require_private_fixture(Path("tests/fixtures/cdl/local_subckts/demo.cdl"))


def test_require_private_fixture_returns_path_when_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES", "1")
    path = tmp_path / "demo.cdl"
    path.write_text(".subckt demo A Y VDD VSS\n.ends demo\n", encoding="utf-8")

    assert require_private_fixture(path) == path

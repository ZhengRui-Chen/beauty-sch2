from __future__ import annotations

import os
from pathlib import Path

import pytest

PRIVATE_FIXTURE_ENV = "BEAUTY_SCH_ENABLE_PRIVATE_FIXTURES"


def require_private_fixture(path: Path) -> Path:
    """Return `path` when private fixtures are explicitly enabled.

    Tests that depend on licensed or internal CDL/SPICE data must call this
    helper so public CI stays green without private assets.
    """

    if os.getenv(PRIVATE_FIXTURE_ENV) != "1":
        pytest.skip(f"private fixture disabled; set {PRIVATE_FIXTURE_ENV}=1 to enable")

    if not path.exists():
        pytest.fail(f"private fixture missing: {path}")

    return path

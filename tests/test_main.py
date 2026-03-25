from __future__ import annotations

import logging
from pathlib import Path

from pytest import CaptureFixture, LogCaptureFixture


def test_main_no_args_returns_error_code() -> None:
    import main

    assert main.main([]) == 2


def test_main_version_prints_banner(capsys: CaptureFixture[str]) -> None:
    import main

    assert main.main(["--version"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "beauty-sch v" in out
    assert "╔╗" in out


def test_main_parses_and_logs_summary(
    tmp_path: Path, caplog: LogCaptureFixture
) -> None:
    import main

    cdl = tmp_path / "inv.cdl"
    cdl.write_text(
        """
        .SUBCKT INV A Y VDD VSS
        M1 Y A VSS VSS nch w=1u l=60n
        M2 Y A VDD VDD pch w=2u l=60n
        D1 Y VSS dio area=1
        D2 Y VSS diodenx area=1
        .ENDS INV
        """,
        encoding="utf-8",
    )

    caplog.set_level(logging.INFO, logger="beauty_sch.main")
    assert main.main([str(cdl), "--log-level", "INFO"]) == 0

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "subckt=INV" in messages
    assert "graph nodes=" in messages

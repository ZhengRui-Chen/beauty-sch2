from __future__ import annotations

import logging
from pathlib import Path

from pytest import CaptureFixture, LogCaptureFixture, MonkeyPatch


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


def test_main_render_cell_version_prints_banner(capsys: CaptureFixture[str]) -> None:
    import main

    assert main.main(["render-cell", "--version"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "beauty-sch v" in out
    assert "╔╗" in out


def test_main_render_cell_version_uses_render_mode(monkeypatch: MonkeyPatch) -> None:
    import main

    def _fake_main_render_cell(argv: list[str]) -> int:
        assert argv == ["--version"]
        return 17

    monkeypatch.setattr(main, "_main_render_cell", _fake_main_render_cell)
    assert main.main(["render-cell", "--version"]) == 17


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


def test_main_render_cell_writes_svg(tmp_path: Path) -> None:
    import main

    cdl = tmp_path / "inv_render.cdl"
    cdl.write_text(
        """
        .SUBCKT INV A Y VDD VSS
        M1 Y A VSS VSS nch w=1u l=60n
        M2 Y A VDD VDD pch w=2u l=60n
        .ENDS INV
        """,
        encoding="utf-8",
    )
    svg_out = tmp_path / "inv.svg"

    rc = main.main(
        [
            "render-cell",
            str(cdl),
            "--mapping",
            "tests/fixtures/cdl/mapping/example_mapping.py",
            "--mapping-name",
            "example_mapping",
            "--subckt",
            "INV",
            "--svg-out",
            str(svg_out),
        ]
    )

    assert rc == 0
    assert svg_out.exists()
    svg_text = svg_out.read_text(encoding="utf-8")
    assert "<svg" in svg_text


def test_main_allows_analysis_mode_with_cdl_path_named_render_cell(
    tmp_path: Path, caplog: LogCaptureFixture, monkeypatch: MonkeyPatch
) -> None:
    import main

    cdl = tmp_path / "render-cell"
    cdl.write_text(
        """
        .SUBCKT INV A Y VDD VSS
        M1 Y A VSS VSS nch w=1u l=60n
        M2 Y A VDD VDD pch w=2u l=60n
        .ENDS INV
        """,
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO, logger="beauty_sch.main")
    assert main.main(["render-cell", "--log-level", "INFO"]) == 0

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "subckt=INV" in messages

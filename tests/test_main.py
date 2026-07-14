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


def test_main_writes_complete_drawing_artifacts(tmp_path: Path) -> None:
    import main

    artifact_dir = tmp_path / "pipeline"
    final_svg = tmp_path / "nand2.svg"
    assert (
        main.main(
            [
                "tests/fixtures/cdl/valid/pipeline_nand2_x1.cdl",
                "--pipeline-dir",
                str(artifact_dir),
                "--schematic-svg",
                str(final_svg),
                "--seed",
                "11",
            ]
        )
        == 0
    )

    assert final_svg.exists()
    assert (artifact_dir / "00-input.json").exists()
    assert (artifact_dir / "02-place.svg").exists()
    assert (artifact_dir / "quality.json").exists()
    assert (artifact_dir / "final.svg").exists()


def test_main_can_force_full_wires_and_visible_bulk(tmp_path: Path) -> None:
    import main

    final_svg = tmp_path / "nand2-full.svg"
    assert (
        main.main(
            [
                "tests/fixtures/cdl/valid/pipeline_nand2_x1.cdl",
                "--schematic-svg",
                str(final_svg),
                "--wire-all",
                "--show-bulk",
            ]
        )
        == 0
    )

    svg = final_svg.read_text(encoding="utf-8")
    assert 'data-label="A"' not in svg
    assert 'data-terminal="MPA.b"' in svg


def test_main_writes_semantic_visual_compiler_artifacts(tmp_path: Path) -> None:
    import main

    artifact_dir = tmp_path / "semantic"
    final_svg = tmp_path / "mux.svg"
    assert (
        main.main(
            [
                "tests/fixtures/cdl/valid/pipeline_tg_mux_tree4_x1.cdl",
                "--compiler",
                "semantic",
                "--pipeline-dir",
                str(artifact_dir),
                "--schematic-svg",
                str(final_svg),
            ]
        )
        == 0
    )

    assert final_svg.exists()
    assert (artifact_dir / "semantic.json").exists()
    assert (artifact_dir / "program.json").exists()
    assert (artifact_dir / "evaluation.json").exists()
    assert (artifact_dir / "events.json").exists()
    assert (artifact_dir / "final.svg").exists()

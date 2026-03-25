from __future__ import annotations

from pathlib import Path

from beauty_sch.cdl.errors import CdlErrorDetail, CdlSyntaxError
from beauty_sch.cdl.ir import SourceSpan


def test_cdl_error_detail_format_includes_location() -> None:
    detail = CdlErrorDetail(
        message="Unexpected token",
        loc=SourceSpan(file=Path("demo.cdl"), line=12, col=3),
        context="in .subckt INV",
    )
    rendered = detail.format()
    assert "Unexpected token" in rendered
    assert "demo.cdl:12:3" in rendered
    assert "in .subckt INV" in rendered


def test_cdl_syntax_error_str_uses_detail_format() -> None:
    detail = CdlErrorDetail(
        message="Bad line",
        loc=SourceSpan(file=Path("x.spi"), line=1, col=1),
    )
    exc = CdlSyntaxError(detail)
    assert "Bad line" in str(exc)
    assert "x.spi:1:1" in str(exc)

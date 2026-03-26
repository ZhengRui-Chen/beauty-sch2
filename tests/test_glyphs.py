from __future__ import annotations

from beauty_sch.schematic.glyphs import MosGlyphKind, build_mos_glyph


def test_nmos_glyph_uses_left_gate_and_right_source_drain() -> None:
    glyph = build_mos_glyph(MosGlyphKind.NMOS)

    gate = glyph.anchor_by_name("G")
    source = glyph.anchor_by_name("S")
    drain = glyph.anchor_by_name("D")

    assert gate is not None
    assert source is not None
    assert drain is not None
    assert gate.x < source.x
    assert gate.x < drain.x
    assert source.y < drain.y
    assert gate.x % 10.0 == 0.0
    assert source.x % 10.0 == 0.0
    assert drain.x % 10.0 == 0.0
    assert gate.y % 10.0 == 0.0
    assert source.y % 10.0 == 0.0
    assert drain.y % 10.0 == 0.0
    assert glyph.circles == ()


def test_pmos_glyph_adds_gate_bubble() -> None:
    glyph = build_mos_glyph(MosGlyphKind.PMOS)

    gate = glyph.anchor_by_name("G")
    assert gate is not None
    assert glyph.anchor_by_name("S") is not None
    assert glyph.anchor_by_name("D") is not None
    assert all(anchor.x % 10.0 == 0.0 for anchor in glyph.anchors)
    assert all(anchor.y % 10.0 == 0.0 for anchor in glyph.anchors)
    assert len(glyph.circles) == 1
    assert glyph.circles[0].radius > 0.0
    gate_line = next(line for line in glyph.lines if line.role == "gate")
    assert glyph.circles[0].cx < gate_line.x1
    assert glyph.circles[0].cx > gate.x


def test_mos_glyph_draws_pin_stubs_to_source_and_drain() -> None:
    glyph = build_mos_glyph(MosGlyphKind.NMOS)

    source = glyph.anchor_by_name("S")
    drain = glyph.anchor_by_name("D")

    assert source is not None
    assert drain is not None
    assert any(
        line.role == "source_pin_stub"
        and (line.x1, line.y1, line.x2, line.y2)
        == (source.x, source.y, source.x, source.y + 4.0)
        for line in glyph.lines
    )
    assert any(
        line.role == "drain_pin_stub"
        and (line.x1, line.y1, line.x2, line.y2)
        == (drain.x, drain.y - 4.0, drain.x, drain.y)
        for line in glyph.lines
    )


def test_tg_pair_glyph_exposes_data_and_enable_anchors() -> None:
    glyph = build_mos_glyph(MosGlyphKind.TG_PAIR)

    left = glyph.anchor_by_name("L")
    right = glyph.anchor_by_name("R")
    en_n = glyph.anchor_by_name("EN_N")
    en_p = glyph.anchor_by_name("EN_P")

    assert left is not None
    assert right is not None
    assert en_n is not None
    assert en_p is not None
    assert left.x < right.x
    assert en_n.y < en_p.y

"""SVG serialization for schematic `DrawCell` objects."""

from __future__ import annotations

from html import escape

from beauty_sch.schematic.draw_ir import (
    DrawCell,
    Junction,
    Rail,
    Symbol,
    Wire,
    WireSegment,
)


def draw_cell_to_svg(draw_cell: DrawCell) -> str:
    """Serialize a `DrawCell` into a deterministic SVG string."""

    width = _fmt_num(draw_cell.width)
    height = _fmt_num(draw_cell.height)
    cell_id = f"cell-{_css_token(draw_cell.name)}"
    lines: list[str] = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'id="{cell_id}" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        )
    ]
    lines.append(f"<title>{escape(draw_cell.name)}</title>")

    lines.extend(_render_rails(draw_cell.rails))
    lines.extend(_render_wires(draw_cell.wires))
    lines.extend(_render_symbols(draw_cell.symbols))
    lines.extend(_render_junctions(draw_cell.junctions))
    lines.append("</svg>")
    return "\n".join(lines)


def normalize_svg(svg_text: str) -> str:
    """Normalize SVG text for snapshot-style assertions."""

    return "\n".join(line.strip() for line in svg_text.splitlines() if line.strip())


def _render_rails(rails: list[Rail]) -> list[str]:
    ordered = sorted(rails, key=lambda rail: (rail.y, rail.name))
    lines = ['<g id="rails">']
    for rail in ordered:
        rail_token = _css_token(rail.name)
        lines.append(
            f'<line x1="{_fmt_num(rail.x1)}" y1="{_fmt_num(rail.y)}" '
            f'x2="{_fmt_num(rail.x2)}" y2="{_fmt_num(rail.y)}" '
            f'class="rail rail-{rail_token}" stroke="#111" '
            'stroke-width="2" stroke-linecap="round" />'
        )
    for rail in ordered:
        lines.append(
            f'<text x="4" y="{_fmt_num(rail.y - 4.0)}" '
            'class="label rail-label" fill="#111" font-size="12">'
            f"{escape(rail.name)}</text>"
        )
    lines.append("</g>")
    return lines


def _render_wires(wires: list[Wire]) -> list[str]:
    ordered = sorted(wires, key=_wire_sort_key)
    lines = ['<g id="wires">']
    for wire in ordered:
        token = _css_token(wire.net)
        segments = sorted(wire.segments, key=_segment_sort_key)
        for segment in segments:
            lines.append(
                f'<line x1="{_fmt_num(segment.x1)}" y1="{_fmt_num(segment.y1)}" '
                f'x2="{_fmt_num(segment.x2)}" y2="{_fmt_num(segment.y2)}" '
                f'class="wire wire-{token}" stroke="#111" '
                'stroke-width="1.5" stroke-linecap="round" />'
            )
    for wire in ordered:
        if wire.label is None:
            continue
        segment = sorted(wire.segments, key=_segment_sort_key)[0]
        lines.append(
            f'<text x="{_fmt_num(segment.x2 + 4.0)}" '
            f'y="{_fmt_num(segment.y2 - 4.0)}" class="label wire-label" '
            'fill="#111" font-size="12">'
            f"{escape(wire.label)}</text>"
        )
    lines.append("</g>")
    return lines


def _render_symbols(symbols: list[Symbol]) -> list[str]:
    ordered = sorted(symbols, key=lambda symbol: (symbol.x, symbol.y, symbol.symbol_id))
    lines = ['<g id="symbols">']
    for symbol in ordered:
        token = _css_token(symbol.symbol_type)
        lines.append(
            f'<rect x="{_fmt_num(symbol.x)}" y="{_fmt_num(symbol.y)}" '
            f'width="{_fmt_num(symbol.width)}" height="{_fmt_num(symbol.height)}" '
            f'class="symbol symbol-{token}" fill="none" stroke="#111" '
            'stroke-width="1.5" />'
        )
    for symbol in ordered:
        if symbol.label is None:
            continue
        lines.append(
            f'<text x="{_fmt_num(symbol.x + 2.0)}" '
            f'y="{_fmt_num(symbol.y - 4.0)}" class="label symbol-label" '
            'fill="#111" font-size="12">'
            f"{escape(symbol.label)}</text>"
        )
    lines.append("</g>")
    return lines


def _render_junctions(junctions: list[Junction]) -> list[str]:
    ordered = sorted(junctions, key=lambda junction: (junction.x, junction.y))
    lines = ['<g id="junctions">']
    for junction in ordered:
        lines.append(
            f'<circle cx="{_fmt_num(junction.x)}" cy="{_fmt_num(junction.y)}" '
            'r="2" class="junction" fill="#111" />'
        )
    lines.append("</g>")
    return lines


def _wire_sort_key(
    wire: Wire,
) -> tuple[str, tuple[tuple[float, float, float, float], ...]]:
    return (
        wire.net,
        tuple(
            (_segment_sort_key(segment))
            for segment in sorted(wire.segments, key=_segment_sort_key)
        ),
    )


def _segment_sort_key(segment: WireSegment) -> tuple[float, float, float, float]:
    return (segment.x1, segment.y1, segment.x2, segment.y2)


def _fmt_num(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _css_token(value: str) -> str:
    sanitized = "".join(
        ch.lower() if ch.isalnum() or ch in {"_", "-"} else "_" for ch in value
    )
    return sanitized or "x"

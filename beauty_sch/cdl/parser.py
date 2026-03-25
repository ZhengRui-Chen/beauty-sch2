"""A minimal, typed CDL (SPICE-like) parser for a flat netlist subset.

Supported subset:
- `.SUBCKT ... .ENDS` blocks
- Leaf devices described via `CdlDeviceMapping` line formats and model mapping
  (currently MOSFETs and diodes in the IR).

Deliberately *not* supported yet:
- Hierarchical `X...` instances
- Arbitrary elements (R/C/L/V/I/etc.) unless configured and represented in the IR
- `.include` expansion (handled by callers for now)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beauty_sch.cdl.errors import (
    CdlErrorDetail,
    CdlMappingError,
    CdlSyntaxError,
    CdlUnknownModelError,
    CdlUnsupportedFeatureError,
)
from beauty_sch.cdl.ir import (
    CdlValue,
    Device,
    DeviceKind,
    DiodeDevice,
    DiodePins,
    MosDevice,
    MosPins,
    Netlist,
    NetlistMetadata,
    SourceSpan,
    Subckt,
)
from beauty_sch.cdl.mapping import CdlDeviceMapping, PinRole


@dataclass(frozen=True, slots=True)
class _Statement:
    text: str
    start_line: int
    end_line: int


def parse_cdl_text(
    text: str, *, mapping: CdlDeviceMapping, source: Path | None = None
) -> Netlist:
    """Parse `text` into a `Netlist` using `mapping`.

    Args:
        text: CDL netlist contents.
        mapping: Device mapping configuration (line formats + model mapping).
        source: Optional origin path for error locations.

    Raises:
        CdlParseError: For syntax/structure errors in the input or unsupported
            features.
        BeautySchConfigError: If `mapping.validate()` fails.
    """

    mapping.validate()

    netlist = Netlist(metadata=NetlistMetadata())
    if source is not None:
        netlist.metadata.source_files.append(source)

    current: Subckt | None = None
    current_context: str | None = None
    current_start_line: int | None = None

    for stmt in _iter_statements(text, source=source):
        tokens = _tokenize(stmt.text)
        if not tokens:
            continue

        head = tokens[0]
        if head.startswith("."):
            keyword = head[1:].lower()
            if keyword == "subckt":
                if current is not None:
                    raise CdlUnsupportedFeatureError(
                        _detail(
                            "Nested .subckt is not supported",
                            source=source,
                            line=stmt.start_line,
                            context=current_context,
                        )
                    )
                current, current_context = _parse_subckt_header(
                    tokens,
                    source=source,
                    start_line=stmt.start_line,
                    end_line=stmt.end_line,
                )
                current_start_line = stmt.start_line
                continue

            if keyword == "ends":
                if current is None:
                    raise CdlSyntaxError(
                        _detail(
                            ".ends without matching .subckt",
                            source=source,
                            line=stmt.start_line,
                        )
                    )
                _close_subckt(
                    current,
                    tokens,
                    source=source,
                    ends_line=stmt.end_line,
                    context=current_context,
                )
                if current.name in netlist.subckts:
                    raise CdlSyntaxError(
                        _detail(
                            f"Duplicate .subckt name '{current.name}'",
                            source=source,
                            line=current_start_line,
                        )
                    )
                netlist.subckts[current.name] = current
                current = None
                current_context = None
                current_start_line = None
                continue

            # Ignore other directives for now.
            continue

        if current is None:
            # Ignore non-directive statements outside of subckts.
            continue

        device = _parse_device_line(
            tokens,
            mapping=mapping,
            source=source,
            start_line=stmt.start_line,
            end_line=stmt.end_line,
            context=current_context,
        )
        current.devices.append(device)

    if current is not None:
        raise CdlSyntaxError(
            _detail(
                f"Unterminated .subckt '{current.name}'",
                source=source,
                line=current_start_line,
                context=current_context,
            )
        )

    return netlist


def parse_cdl_file(path: Path, *, mapping: CdlDeviceMapping) -> Netlist:
    """Parse a CDL file into a `Netlist`.

    Note: `.include` expansion is not performed by this parser yet.
    """

    text = path.read_text(encoding="utf-8", errors="surrogateescape")
    return parse_cdl_text(text, mapping=mapping, source=path)


def _iter_statements(text: str, *, source: Path | None) -> list[_Statement]:
    statements: list[_Statement] = []

    current_parts: list[str] = []
    start_line: int | None = None
    end_line: int | None = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if _is_comment_line(raw_line):
            continue

        if raw_line.lstrip().startswith("+"):
            if start_line is None:
                raise CdlSyntaxError(
                    _detail(
                        "Continuation line without a previous statement",
                        source=source,
                        line=line_no,
                    )
                )
            current_parts.append(raw_line.lstrip()[1:].strip())
            end_line = line_no
            continue

        if start_line is not None:
            statements.append(
                _Statement(
                    text=" ".join(current_parts),
                    start_line=start_line,
                    end_line=end_line or start_line,
                )
            )

        current_parts = [raw_line.strip()]
        start_line = line_no
        end_line = line_no

    if start_line is not None:
        statements.append(
            _Statement(
                text=" ".join(current_parts),
                start_line=start_line,
                end_line=end_line or start_line,
            )
        )

    return statements


def _is_comment_line(line: str) -> bool:
    return line.lstrip().startswith("*")


def _tokenize(statement: str) -> list[str]:
    content = statement
    if ";" in content:
        content = content.split(";", 1)[0]
    return content.split()


def _detail(
    message: str,
    *,
    source: Path | None,
    line: int | None,
    context: str | None = None,
) -> CdlErrorDetail:
    return CdlErrorDetail(
        message=message,
        loc=SourceSpan(file=source, line=line, col=1),
        context=context,
    )


def _parse_subckt_header(
    tokens: list[str],
    *,
    source: Path | None,
    start_line: int,
    end_line: int,
) -> tuple[Subckt, str]:
    if len(tokens) < 2:
        raise CdlSyntaxError(
            _detail("Missing subckt name", source=source, line=start_line)
        )
    name = tokens[1]

    port_tokens = tokens[2:]
    for token in port_tokens:
        if any(ch in token for ch in ("=", ":")):
            raise CdlUnsupportedFeatureError(
                _detail(
                    f"Unsupported token in .subckt header: '{token}'",
                    source=source,
                    line=start_line,
                )
            )
    loc = SourceSpan(file=source, line=start_line, col=1, end_line=end_line, end_col=1)
    subckt = Subckt(name=name, ports=port_tokens, loc=loc)
    return subckt, f"in .subckt {name}"


def _close_subckt(
    subckt: Subckt,
    tokens: list[str],
    *,
    source: Path | None,
    ends_line: int,
    context: str | None,
) -> None:
    if len(tokens) >= 2:
        ends_name = tokens[1]
        if ends_name != subckt.name:
            raise CdlSyntaxError(
                _detail(
                    f"Mismatched .ends '{ends_name}'; expected '{subckt.name}'",
                    source=source,
                    line=ends_line,
                    context=context,
                )
            )

    subckt.loc = SourceSpan(
        file=subckt.loc.file,
        line=subckt.loc.line,
        col=subckt.loc.col,
        end_line=ends_line,
        end_col=1,
    )


def _parse_params(tokens: list[str]) -> dict[str, CdlValue]:
    params: dict[str, CdlValue] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "=":
            i += 1
            continue

        if "=" in token:
            key, value = token.split("=", 1)
            if value == "" and i + 1 < len(tokens) and tokens[i + 1] != "=":
                value = tokens[i + 1]
                i += 1
            if key:
                params[key] = CdlValue(raw=value)
            i += 1
            continue

        if i + 2 < len(tokens) and tokens[i + 1] == "=":
            key = token
            value = tokens[i + 2]
            params[key] = CdlValue(raw=value)
            i += 3
            continue

        i += 1

    return params


def _parse_device_line(
    tokens: list[str],
    *,
    mapping: CdlDeviceMapping,
    source: Path | None,
    start_line: int,
    end_line: int,
    context: str | None,
) -> Device:
    name = tokens[0]
    prefix = name[0]
    line_format = mapping.get_line_format(prefix)
    if line_format is None:
        if prefix.upper() == "X":
            raise CdlUnsupportedFeatureError(
                _detail(
                    "Hierarchical 'X' instances are not supported",
                    source=source,
                    line=start_line,
                    context=context,
                )
            )
        raise CdlUnsupportedFeatureError(
            _detail(
                f"Unsupported instance prefix '{prefix}'",
                source=source,
                line=start_line,
                context=context,
            )
        )

    if len(tokens) <= 1 + line_format.pin_count:
        raise CdlSyntaxError(
            _detail(
                f"Too few tokens for '{prefix}' instance '{name}'",
                source=source,
                line=start_line,
                context=context,
            )
        )

    model_pos = 1 + line_format.effective_model_index_after_name
    if len(tokens) <= model_pos:
        raise CdlSyntaxError(
            _detail(
                f"Missing model for '{prefix}' instance '{name}'",
                source=source,
                line=start_line,
                context=context,
            )
        )

    pin_tokens = tokens[1 : 1 + line_format.pin_count]
    model = tokens[model_pos]
    params = _parse_params(tokens[model_pos + 1 :])

    pin_map: dict[PinRole, str] = {}
    for role, token in zip(line_format.pin_roles, pin_tokens, strict=False):
        if role in pin_map:
            raise CdlMappingError(
                _detail(
                    f"Duplicate pin role '{role}' in mapping for prefix '{prefix}'",
                    source=source,
                    line=start_line,
                    context=context,
                )
            )
        pin_map[role] = token

    match = _lookup_model(model, mapping=mapping)
    if match is None:
        raise CdlUnknownModelError(
            model=model,
            detail=_detail(
                f"Unknown model '{model}'",
                source=source,
                line=start_line,
                context=context,
            ),
        )
    kind, allowed_prefixes = match
    if not mapping.is_prefix_allowed(allowed_prefixes=allowed_prefixes, prefix=prefix):
        raise CdlMappingError(
            _detail(
                f"Model '{model}' is not allowed for prefix '{prefix}'",
                source=source,
                line=start_line,
                context=context,
            )
        )

    loc = SourceSpan(file=source, line=start_line, col=1, end_line=end_line, end_col=1)
    if kind == DeviceKind.DIODE:
        diode_pins = _extract_diode_pins(
            pin_map, source=source, line=start_line, context=context
        )
        return DiodeDevice(
            name=name, pins=diode_pins, model=model, params=params, loc=loc
        )

    mos_pins = _extract_mos_pins(
        pin_map, source=source, line=start_line, context=context
    )
    return MosDevice(
        name=name, kind=kind, pins=mos_pins, model=model, params=params, loc=loc
    )


def _lookup_model(
    model: str, *, mapping: CdlDeviceMapping
) -> tuple[DeviceKind, tuple[str, ...] | None] | None:
    model_def = mapping.get_model_def(model)
    if model_def is not None:
        return (model_def.kind, model_def.allowed_prefixes)

    pattern_def = mapping.match_model_pattern(model)
    if pattern_def is not None:
        return (pattern_def.kind, pattern_def.allowed_prefixes)

    return None


def _extract_mos_pins(
    pin_map: dict[PinRole, str], *, source: Path | None, line: int, context: str | None
) -> MosPins:
    missing = [
        r for r in (PinRole.D, PinRole.G, PinRole.S, PinRole.B) if r not in pin_map
    ]
    if missing:
        raise CdlMappingError(
            _detail(
                f"Missing MOS pin roles: {', '.join(r.value for r in missing)}",
                source=source,
                line=line,
                context=context,
            )
        )
    return MosPins(
        d=pin_map[PinRole.D],
        g=pin_map[PinRole.G],
        s=pin_map[PinRole.S],
        b=pin_map[PinRole.B],
    )


def _extract_diode_pins(
    pin_map: dict[PinRole, str], *, source: Path | None, line: int, context: str | None
) -> DiodePins:
    missing = [r for r in (PinRole.A, PinRole.C) if r not in pin_map]
    if missing:
        raise CdlMappingError(
            _detail(
                f"Missing diode pin roles: {', '.join(r.value for r in missing)}",
                source=source,
                line=line,
                context=context,
            )
        )
    return DiodePins(a=pin_map[PinRole.A], c=pin_map[PinRole.C])

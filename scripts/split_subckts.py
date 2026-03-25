"""Split SPICE/CDL `.subckt ... .ends` blocks into per-subckt files.

This is intended for *local* test fixtures that may contain IP-sensitive PDK
content. Pair this with `.gitignore` rules to keep netlists out of git.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from beauty_sch.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SubcktBlock:
    """A single `.subckt ... .ends` block extracted from a netlist file."""

    name: str
    lines: list[str]
    start_line: int
    end_line: int

    def render(self) -> str:
        text = "".join(self.lines)
        return text if text.endswith("\n") else f"{text}\n"


_SUBCKT_RE = re.compile(r"^\s*\.subckt\s+(\S+)\b", re.IGNORECASE)
_ENDS_RE = re.compile(r"^\s*\.ends\b(?:\s+(\S+)\b)?", re.IGNORECASE)


def split_subckts(text: str, *, source: Path | None = None) -> list[SubcktBlock]:
    """Extract `.subckt` blocks from `text`.

    Args:
        text: Netlist contents.
        source: Optional path for error messages only.

    Returns:
        A list of extracted blocks in source order.

    Raises:
        ValueError: If the netlist contains nested/unterminated subckts or
            mismatched `.ends` statements.
    """

    blocks: list[SubcktBlock] = []
    current_name: str | None = None
    current_lines: list[str] = []
    start_line: int | None = None

    for line_no, line in enumerate(text.splitlines(keepends=True), start=1):
        if current_name is None:
            match = _SUBCKT_RE.match(line)
            if match is None:
                continue
            current_name = match.group(1)
            current_lines = [line]
            start_line = line_no
            continue

        subckt_match = _SUBCKT_RE.match(line)
        if subckt_match is not None:
            origin = f" ({source})" if source is not None else ""
            raise ValueError(
                f"Nested .subckt at line {line_no}{origin}; "
                f"previous .subckt '{current_name}' not closed"
            )

        current_lines.append(line)
        ends_match = _ENDS_RE.match(line)
        if ends_match is None:
            continue

        ends_name = ends_match.group(1)
        if ends_name is not None and ends_name != current_name:
            origin = f" ({source})" if source is not None else ""
            raise ValueError(
                f"Mismatched .ends '{ends_name}' at line {line_no}{origin}; "
                f"expected '{current_name}'"
            )

        if start_line is None:
            raise AssertionError("start_line must be set when in a subckt block")

        blocks.append(
            SubcktBlock(
                name=current_name,
                lines=current_lines,
                start_line=start_line,
                end_line=line_no,
            )
        )
        current_name = None
        current_lines = []
        start_line = None

    if current_name is not None:
        origin = f" ({source})" if source is not None else ""
        raise ValueError(f"Unterminated .subckt '{current_name}'{origin}")

    return blocks


def _sanitize_filename(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._+-]+", "_", name).strip("._-+")
    return sanitized if sanitized else "subckt"


def write_subckts(
    *,
    source_file: Path,
    out_dir: Path,
    extension: str | None = None,
    overwrite: bool = False,
    group_by_source: bool = False,
) -> int:
    """Write each `.subckt` in `source_file` into `out_dir`.

    By default, outputs are *flat* files named:
    `<source_stem>__<subckt_name><maybe_index><ext>`.
    If `group_by_source=True`, outputs go under `out_dir/<source_stem>/...`.
    """

    text = source_file.read_text(encoding="utf-8", errors="surrogateescape")
    blocks = split_subckts(text, source=source_file)

    file_extension = (
        extension if extension is not None else "".join(source_file.suffixes)
    )
    if not file_extension.startswith("."):
        file_extension = f".{file_extension}"

    out_dir.mkdir(parents=True, exist_ok=True)
    per_source_dir = out_dir / source_file.stem if group_by_source else out_dir
    if group_by_source:
        per_source_dir.mkdir(parents=True, exist_ok=True)

    used: dict[str, int] = {}
    written = 0
    for block in blocks:
        base = _sanitize_filename(block.name)
        index = used.get(base, 0)
        used[base] = index + 1
        suffix = f"__{index}" if index else ""
        source_prefix = f"{_sanitize_filename(source_file.stem)}__"
        name_prefix = source_prefix if not group_by_source else ""
        dest = per_source_dir / f"{name_prefix}{base}{suffix}{file_extension}"
        if dest.exists() and not overwrite:
            continue
        dest.write_text(block.render(), encoding="utf-8", errors="surrogateescape")
        written += 1
    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input netlist files (.cdl/.spi).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory root for per-subckt files.",
    )
    parser.add_argument(
        "--ext",
        type=str,
        default=None,
        help="Output extension (default: preserve input extension).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument(
        "--group-by-source",
        action="store_true",
        help="Write outputs under `out_dir/<source_stem>/` (default: flat).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    configure_logging(level=args.log_level)
    logger.info("Splitting %d input file(s)", len(args.inputs))

    total_written = 0
    for input_path in args.inputs:
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        total_written += write_subckts(
            source_file=input_path,
            out_dir=args.out_dir,
            extension=args.ext,
            overwrite=args.overwrite,
            group_by_source=args.group_by_source,
        )

    logger.info("Wrote %d subckt files into %s", total_written, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

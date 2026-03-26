"""CLI entry point for quick CDL parsing and analysis."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType

import networkx as nx

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    MappingOptions,
    ModelPatternDef,
    NetRoleRules,
    PinRole,
    Subckt,
    bipartite_multigraph_to_dot,
    bipartite_multigraph_to_pydot,
    build_bipartite_multigraph,
    build_connectivity,
    parse_cdl_file,
)
from beauty_sch.logging_utils import configure_logging, get_logger
from beauty_sch.schematic import render_subckt

APP_NAME = "beauty-sch"
LOGO = """╔╗ ┌─┐┌─┐┬ ┬┌┬┐┬ ┬╔═╗┌─┐┬ ┬
╠╩╗├┤ ├─┤│ │ │ └┬┘╚═╗│  ├─┤
╚═╝└─┘┴ ┴└─┘ ┴  ┴ ╚═╝└─┘┴ ┴
"""


def _get_version() -> str:
    try:
        return version(APP_NAME)
    except PackageNotFoundError:
        pass

    try:
        pyproject = Path(__file__).with_name("pyproject.toml")
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = data.get("project", {})
        if isinstance(project, dict):
            v = project.get("version")
            if isinstance(v, str) and v:
                return v
    except OSError:
        pass

    return "0.0.0"


def _banner() -> str:
    return f"{LOGO}{APP_NAME} v{_get_version()}"


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Returns:
        POSIX-like exit code (0 for success).
    """

    resolved_argv = list(argv) if argv is not None else sys.argv[1:]
    if _is_render_cell_mode(resolved_argv):
        return _main_render_cell(resolved_argv[1:])

    parser = _build_arg_parser()
    try:
        args = parser.parse_args(resolved_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.version:
        print(_banner())
        return 0

    if args.cdl is None:
        parser.print_usage(sys.stderr)
        return 2

    print(_banner())

    configure_logging(level=args.log_level)
    logger = get_logger("main")

    mapping = _resolve_mapping(
        mapping_path=args.mapping,
        mapping_name=args.mapping_name,
        logger=logger,
    )
    subckt, exit_code = _load_selected_subckt(
        cdl_path=args.cdl,
        mapping=mapping,
        list_subckts=args.list_subckts,
        requested_subckt=args.subckt,
        logger=logger,
    )
    if subckt is None:
        return exit_code

    _log_subckt_summary(subckt, logger=logger)

    base_rules = NetRoleRules()
    rules: NetRoleRules | None = None
    if args.power_net or args.ground_net:
        rules = NetRoleRules(
            power_nets=base_rules.power_nets + tuple(args.power_net),
            ground_nets=base_rules.ground_nets + tuple(args.ground_net),
        )

    graph = build_bipartite_multigraph(subckt, net_role_rules=rules)
    _log_graph_summary(graph, logger=logger)

    if args.dot_out is not None:
        dot_text = bipartite_multigraph_to_dot(graph, graph_name=subckt.name)
        args.dot_out.write_text(dot_text, encoding="utf-8")
        logger.info("Wrote DOT: %s", args.dot_out)

    if args.png_out is not None:
        dot = bipartite_multigraph_to_pydot(graph, graph_name=subckt.name)
        try:
            ok = dot.write(str(args.png_out), format="png")
        except Exception:
            logger.exception("Failed to render PNG via Graphviz")
            return 2
        if not ok:
            logger.error("Graphviz returned failure while rendering PNG")
            return 2
        logger.info("Wrote PNG: %s", args.png_out)

    return 0


def _main_render_cell(argv: list[str]) -> int:
    if "--version" in argv:
        print(_banner())
        return 0

    parser = _build_render_cell_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.version:
        print(_banner())
        return 0

    print(_banner())

    configure_logging(level=args.log_level)
    logger = get_logger("main")

    mapping = _resolve_mapping(
        mapping_path=args.mapping,
        mapping_name=args.mapping_name,
        logger=logger,
    )
    subckt, exit_code = _load_selected_subckt(
        cdl_path=args.cdl,
        mapping=mapping,
        list_subckts=args.list_subckts,
        requested_subckt=args.subckt,
        logger=logger,
    )
    if subckt is None:
        return exit_code

    result = render_subckt(subckt)
    args.svg_out.write_text(result.svg_text, encoding="utf-8")
    logger.info("Wrote SVG: %s", args.svg_out)
    return 0


def _is_render_cell_mode(argv: list[str]) -> bool:
    if not argv or argv[0] != "render-cell":
        return False

    rest = argv[1:]
    render_flags = {"-h", "--help", "--version", "--svg-out"}
    if any(flag in rest for flag in render_flags):
        return True

    # Disambiguation fallback: if the first token is an existing file path,
    # keep analysis mode to support a CDL file literally named "render-cell".
    return not Path(argv[0]).exists()


def _resolve_mapping(
    *, mapping_path: Path | None, mapping_name: str, logger: logging.Logger
) -> CdlDeviceMapping:
    if mapping_path is None:
        logger.warning("No mapping provided; using a permissive default mapping.")
        return _default_mapping()
    return _load_mapping_from_py(mapping_path, name=mapping_name)


def _load_selected_subckt(
    *,
    cdl_path: Path,
    mapping: CdlDeviceMapping,
    list_subckts: bool,
    requested_subckt: str | None,
    logger: logging.Logger,
) -> tuple[Subckt | None, int]:
    netlist = parse_cdl_file(cdl_path, mapping=mapping)
    if list_subckts:
        for name in sorted(netlist.subckts):
            logger.info("subckt: %s", name)
        return None, 0

    subckt = _select_subckt(netlist.subckts, requested=requested_subckt, logger=logger)
    if subckt is None:
        return None, 2
    return subckt, 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cdl",
        type=Path,
        nargs="?",
        default=None,
        help="Path to a CDL netlist file",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print version and exit",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Python file that provides a CdlDeviceMapping",
    )
    parser.add_argument(
        "--mapping-name",
        default="example_mapping",
        help="Attribute in --mapping to load (function or variable)",
    )
    parser.add_argument(
        "--subckt",
        default=None,
        help="Subckt name to analyze (required if multiple subckts)",
    )
    parser.add_argument(
        "--list-subckts",
        action="store_true",
        help="List available subckts and exit",
    )
    parser.add_argument(
        "--power-net",
        action="append",
        default=[],
        help="Additional exact net name treated as POWER (repeatable)",
    )
    parser.add_argument(
        "--ground-net",
        action="append",
        default=[],
        help="Additional exact net name treated as GROUND (repeatable)",
    )
    parser.add_argument("--dot-out", type=Path, default=None, help="Write DOT to path")
    parser.add_argument("--png-out", type=Path, default=None, help="Write PNG to path")
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING)",
    )
    return parser


def _build_render_cell_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a selected flat CDL subckt to SVG."
    )
    parser.add_argument(
        "cdl",
        type=Path,
        help="Path to a CDL netlist file",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print version and exit",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Python file that provides a CdlDeviceMapping",
    )
    parser.add_argument(
        "--mapping-name",
        default="example_mapping",
        help="Attribute in --mapping to load (function or variable)",
    )
    parser.add_argument(
        "--subckt",
        default=None,
        help="Subckt name to render (required if multiple subckts)",
    )
    parser.add_argument(
        "--list-subckts",
        action="store_true",
        help="List available subckts and exit",
    )
    parser.add_argument(
        "--svg-out",
        type=Path,
        required=True,
        help="Write rendered SVG to path",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING)",
    )
    return parser


def _default_mapping() -> CdlDeviceMapping:
    return CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            ),
            "D": LineFormat(prefix="D", pin_roles=(PinRole.A, PinRole.C)),
        },
        model_patterns=[
            ModelPatternDef(
                pattern=r"^(?:nmos|nfet|nch|dgnfet)[a-z0-9_-]*$",
                kind=DeviceKind.NMOS,
                allowed_prefixes=("M",),
            ),
            ModelPatternDef(
                pattern=r"^(?:pmos|pfet|pch|dgpfet)[a-z0-9_-]*$",
                kind=DeviceKind.PMOS,
                allowed_prefixes=("M",),
            ),
            ModelPatternDef(
                pattern=r"^(?:dio|ndio|pdio)[a-z0-9_-]*$",
                kind=DeviceKind.DIODE,
                allowed_prefixes=("D",),
            ),
        ],
        options=MappingOptions(case_insensitive_model=True),
    )


def _load_mapping_from_py(path: Path, *, name: str) -> CdlDeviceMapping:
    module = _import_module_from_path(path)
    attr: object = getattr(module, name, None)

    if callable(attr):
        mapping = attr()
        if isinstance(mapping, CdlDeviceMapping):
            return mapping
        raise TypeError(f"{path}:{name}() did not return CdlDeviceMapping")

    if isinstance(attr, CdlDeviceMapping):
        return attr

    raise AttributeError(
        f"{path} must define a '{name}' function returning CdlDeviceMapping "
        f"or a '{name}' variable of type CdlDeviceMapping"
    )


def _import_module_from_path(path: Path) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix != ".py":
        raise ValueError(f"Expected a .py file, got: {path}")

    module_name = f"_beauty_sch_mapping_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import module from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _select_subckt(
    subckts: dict[str, Subckt], *, requested: str | None, logger: logging.Logger
) -> Subckt | None:
    if requested is not None:
        if requested not in subckts:
            logger.error(
                "Unknown subckt '%s'. Available: %s", requested, sorted(subckts)
            )
            return None
        return subckts[requested]

    if len(subckts) == 1:
        return next(iter(subckts.values()))

    logger.error(
        "Multiple subckts found (%d). Use --subckt or --list-subckts.",
        len(subckts),
    )
    return None


def _log_subckt_summary(subckt: Subckt, *, logger: logging.Logger) -> None:
    counts: dict[DeviceKind, int] = {k: 0 for k in DeviceKind}
    for device in subckt.devices:
        counts[device.kind] += 1

    conn = build_connectivity(subckt)
    ports = set(conn.ports)
    internal_nets = [n for n in conn.net_to_pins if n not in ports]
    unconnected_ports = [p for p in conn.ports if not conn.net_to_pins.get(p)]

    logger.info(
        "subckt=%s ports=%d devices=%d nets=%d internal_nets=%d",
        subckt.name,
        len(subckt.ports),
        len(subckt.devices),
        len(conn.net_to_pins),
        len(internal_nets),
    )
    logger.info(
        "device_kinds: NMOS=%d PMOS=%d DIODE=%d",
        counts.get(DeviceKind.NMOS, 0),
        counts.get(DeviceKind.PMOS, 0),
        counts.get(DeviceKind.DIODE, 0),
    )
    if unconnected_ports:
        logger.warning("unconnected_ports=%s", list(unconnected_ports))

    hot_nets = sorted(
        conn.net_to_pins.items(),
        key=lambda kv: len(kv[1]),
        reverse=True,
    )[:5]
    for net, pins in hot_nets:
        logger.info("net=%s terminals=%d", net, len(pins))


def _log_graph_summary(
    graph: nx.MultiGraph[tuple[str, str]], *, logger: logging.Logger
) -> None:
    components = list(nx.connected_components(graph))
    sizes = sorted((len(c) for c in components), reverse=True)
    logger.info(
        "graph nodes=%d edges=%d components=%d",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        len(components),
    )
    if sizes:
        logger.info("largest_components=%s", sizes[:5])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

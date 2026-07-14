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
from beauty_sch.drawing import (
    DIAGNOSTIC_RULES,
    IEEE_PUBLICATION_RULES,
    STRICT_NO_CROSSING_RULES,
    AStarRouter,
    ClassicSkin,
    DebugSkin,
    IeeeSkin,
    ManhattanRouter,
    NegotiatedRouter,
    PipelineConfig,
    SchematicSkin,
    SvgRenderer,
    build_drawing_problem,
    built_in_registry,
    draw_subckt,
    write_pipeline_artifacts,
)
from beauty_sch.logging_utils import configure_logging, get_logger
from beauty_sch.visual import (
    EvaluationTier,
    SemanticPipelineConfig,
    realized_diagram_state,
    synthesize_problem,
    write_semantic_pipeline_artifacts,
)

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

    parser = _build_arg_parser()
    try:
        args = parser.parse_args(argv)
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

    mapping: CdlDeviceMapping
    if args.mapping is None:
        logger.warning("No mapping provided; using a permissive default mapping.")
        mapping = _default_mapping()
    else:
        mapping = _load_mapping_from_py(args.mapping, name=args.mapping_name)

    netlist = parse_cdl_file(args.cdl, mapping=mapping)
    if args.list_subckts:
        for name in sorted(netlist.subckts):
            logger.info("subckt: %s", name)
        return 0

    subckt = _select_subckt(netlist.subckts, requested=args.subckt, logger=logger)
    if subckt is None:
        return 2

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

    if args.schematic_svg is not None or args.pipeline_dir is not None:
        skins: dict[str, SchematicSkin] = {
            "ieee": IeeeSkin(),
            "classic": ClassicSkin(),
            "debug": DebugSkin(),
        }
        skin = skins[args.skin]
        drawing_rules = {
            "ieee": IEEE_PUBLICATION_RULES,
            "strict-no-crossing": STRICT_NO_CROSSING_RULES,
            "diagnostic": DIAGNOSTIC_RULES,
        }[args.rule_profile]
        if args.compiler == "semantic":
            semantic_result = synthesize_problem(
                build_drawing_problem(subckt, net_role_rules=rules),
                config=SemanticPipelineConfig(seed=args.seed),
                rules=drawing_rules,
            )
            for tier in semantic_result.evaluation.tiers:
                logger.info(
                    "visual tier=%s required_violations=%d cost=%.4f",
                    tier.tier.value,
                    tier.required_violation_count,
                    tier.cost,
                )
            if args.pipeline_dir is not None:
                paths = write_semantic_pipeline_artifacts(
                    semantic_result,
                    args.pipeline_dir,
                    renderer=SvgRenderer(skin=skin),
                )
                logger.info(
                    "Wrote semantic visual artifacts: %s (%d snapshot files)",
                    paths.output_dir,
                    len(paths.snapshot_files),
                )
            if args.schematic_svg is not None:
                args.schematic_svg.parent.mkdir(parents=True, exist_ok=True)
                SvgRenderer(skin=skin).write(
                    realized_diagram_state(semantic_result.final_diagram),
                    args.schematic_svg,
                )
                logger.info("Wrote semantic schematic SVG: %s", args.schematic_svg)
            required_findings = tuple(
                finding
                for tier_name in (
                    EvaluationTier.ELECTRICAL,
                    EvaluationTier.SEMANTIC,
                )
                for tier in (semantic_result.evaluation.tier(tier_name),)
                if tier is not None
                for finding in tier.findings
                if finding.required
            )
            if required_findings:
                for finding in required_findings:
                    logger.error(
                        "semantic drawing violation: %s %s",
                        finding.code,
                        "; ".join(finding.evidence),
                    )
                return 2
            return 0

        defaults = PipelineConfig()
        config = PipelineConfig(
            partitioners=tuple(args.partitioner) or defaults.partitioners,
            placers=tuple(args.placer) or defaults.placers,
            routers=tuple(args.router) or defaults.routers,
            tidiers=tuple(args.tidier) or defaults.tidiers,
            seed=args.seed,
        )
        registry = built_in_registry()
        registry.register_router(
            AStarRouter(
                use_net_labels=not args.wire_all,
                hide_bulk=not args.show_bulk,
            )
        )
        registry.register_router(
            ManhattanRouter(
                use_net_labels=not args.wire_all,
                hide_bulk=not args.show_bulk,
            )
        )
        registry.register_router(
            NegotiatedRouter(
                use_net_labels=not args.wire_all,
                hide_bulk=not args.show_bulk,
            )
        )
        result = draw_subckt(
            subckt,
            config=config,
            registry=registry,
            net_role_rules=rules,
            rules=drawing_rules,
        )
        for snapshot in result.snapshots[1:]:
            logger.info(
                "drawing stage=%s algorithm=%s hard_violations=%d cost=%.4f",
                snapshot.stage.value,
                snapshot.algorithm,
                len(snapshot.cost.hard_violations),
                snapshot.cost.total,
            )
        logger.info(
            "drawing quality electrical=%s score=%.2f grade=%s",
            result.quality.electrical_status,
            result.quality.score,
            result.quality.grade,
        )

        if args.pipeline_dir is not None:
            manifest = write_pipeline_artifacts(result, args.pipeline_dir, skin=skin)
            logger.info(
                "Wrote pipeline artifacts: %s (%d files)",
                manifest.root,
                len(manifest.files),
            )
        if args.schematic_svg is not None:
            args.schematic_svg.parent.mkdir(parents=True, exist_ok=True)
            SvgRenderer(skin=skin).write(result.final_state, args.schematic_svg)
            logger.info("Wrote schematic SVG: %s", args.schematic_svg)

        if result.quality.electrical_status != "PASS":
            for violation in result.quality.hard_violations:
                logger.error("drawing violation: %s", violation)
            return 2

    return 0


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
        "--schematic-svg",
        type=Path,
        default=None,
        help="Run the drawing flow and write the final schematic SVG",
    )
    parser.add_argument(
        "--compiler",
        choices=("legacy", "semantic"),
        default="legacy",
        help="Drawing compiler: legacy four-stage flow or semantic visual synthesis",
    )
    parser.add_argument(
        "--pipeline-dir",
        type=Path,
        default=None,
        help="Write JSON/SVG snapshots and the independent quality report",
    )
    parser.add_argument(
        "--partitioner",
        action="append",
        choices=("flat", "connectivity", "structural"),
        default=[],
        help="Partition candidate (repeat to compare candidates)",
    )
    parser.add_argument(
        "--placer",
        action="append",
        choices=("cmos-row", "topology", "annealing"),
        default=[],
        help="Placement candidate (repeat to compare candidates)",
    )
    parser.add_argument(
        "--router",
        action="append",
        choices=("manhattan", "astar", "negotiated"),
        default=[],
        help="Routing candidate (repeat to compare candidates)",
    )
    parser.add_argument(
        "--tidier",
        action="append",
        choices=("noop", "orthogonal"),
        default=[],
        help="Tidy candidate (repeat to compare candidates)",
    )
    parser.add_argument(
        "--skin",
        choices=("ieee", "classic", "debug"),
        default="ieee",
        help="Visual skin; geometry and cost are unchanged",
    )
    parser.add_argument(
        "--rule-profile",
        choices=("ieee", "strict-no-crossing", "diagnostic"),
        default="ieee",
        help="Executable geometry, presentation, and crossing policy",
    )
    parser.add_argument(
        "--wire-all",
        action="store_true",
        help="Draw gate-control nets as wires instead of local labels",
    )
    parser.add_argument(
        "--show-bulk",
        action="store_true",
        help="Route and render MOS bulk terminals instead of hiding them",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed used by optimization algorithms",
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

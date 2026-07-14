"""Adapters from the parsed CDL IR into the drawing problem IR."""

from __future__ import annotations

from beauty_sch.cdl import (
    DeviceKind,
    DiodeDevice,
    MosDevice,
    NetRole,
    NetRoleRules,
    Subckt,
    build_bipartite_multigraph,
    build_connectivity,
)
from beauty_sch.drawing.ir import (
    DrawingNet,
    PortSide,
    Primitive,
    PrimitivePin,
    SchematicProblem,
    SchematicState,
)


def build_drawing_problem(
    subckt: Subckt,
    *,
    net_role_rules: NetRoleRules | None = None,
) -> SchematicProblem:
    """Build the immutable drawing problem for one flat CDL subcircuit."""

    connectivity = build_connectivity(subckt)
    graph = build_bipartite_multigraph(subckt, net_role_rules=net_role_rules)

    primitives: list[Primitive] = []
    for device in subckt.devices:
        params = tuple(
            sorted((name, value.raw) for name, value in device.params.items())
        )
        pins: tuple[PrimitivePin, ...]
        if isinstance(device, MosDevice):
            pins = (
                PrimitivePin("d", device.pins.d),
                PrimitivePin("g", device.pins.g),
                PrimitivePin("s", device.pins.s),
                PrimitivePin("b", device.pins.b),
            )
        elif isinstance(device, DiodeDevice):
            pins = (
                PrimitivePin("a", device.pins.a),
                PrimitivePin("c", device.pins.c),
            )
        else:
            raise AssertionError(f"Unhandled device type: {type(device)!r}")
        primitives.append(
            Primitive(
                name=device.name,
                kind=device.kind,
                model=device.model,
                pins=pins,
                params=params,
            )
        )

    port_names = set(subckt.ports)
    nets: list[DrawingNet] = []
    for net_name in connectivity.net_to_pins:
        role_value = graph.nodes[("net", net_name)].get("net_role")
        role = NetRole(role_value) if isinstance(role_value, str) else NetRole.SIGNAL
        nets.append(
            DrawingNet(name=net_name, role=role, is_port=net_name in port_names)
        )

    return SchematicProblem(
        cell_name=subckt.name,
        ports=tuple(subckt.ports),
        primitives=tuple(primitives),
        nets=tuple(nets),
    )


def build_initial_state(
    subckt: Subckt,
    *,
    net_role_rules: NetRoleRules | None = None,
) -> SchematicState:
    """Build the initial drawing checkpoint for a parsed subcircuit."""

    return SchematicState(
        problem=build_drawing_problem(subckt, net_role_rules=net_role_rules)
    )


def can_hide_bulk_terminal(
    problem: SchematicProblem,
    terminal: str,
    net: str,
) -> bool:
    """Return whether a conventional MOS bulk tie may be implicit."""

    device_name, separator, pin_name = terminal.rpartition(".")
    if separator != "." or pin_name != "b":
        return False
    try:
        primitive = problem.primitive(device_name)
        role = problem.net(net).role
    except KeyError:
        return False
    if primitive.kind not in {DeviceKind.PMOS, DeviceKind.NMOS}:
        return False
    if primitive.net_for("b") != net:
        return False
    if primitive.kind == DeviceKind.PMOS:
        return role == NetRole.POWER
    if primitive.kind == DeviceKind.NMOS:
        return role == NetRole.GROUND
    return False


def can_hide_bulk_net(
    problem: SchematicProblem,
    net: str,
    *,
    allow_bulk_only_well: bool = False,
) -> bool:
    """Return whether a bulk-only presentation may omit this whole rail.

    A distinct well port is eligible only when the active rule profile allows
    it, every connection is a polarity-correct MOS bulk, and a separate active
    rail of the same role still supplies source/drain terminals.  The net stays
    in the electrical IR; this decision is presentation-only.
    """

    try:
        role = problem.net(net).role
    except KeyError:
        return False
    if role not in {NetRole.POWER, NetRole.GROUND}:
        return False
    has_non_bulk_terminal = any(
        pin.net == net and pin.terminal != "b"
        for primitive in problem.primitives
        for pin in primitive.pins
    )
    if has_non_bulk_terminal:
        return True
    if allow_bulk_only_well:
        drawing_net = problem.net(net)
        bulk_terminals = tuple(
            f"{primitive.name}.{pin.terminal}"
            for primitive in problem.primitives
            for pin in primitive.pins
            if pin.net == net
        )
        has_active_peer = any(
            candidate.name != net
            and candidate.role == role
            and any(
                pin.net == candidate.name and pin.terminal in {"d", "s"}
                for primitive in problem.primitives
                for pin in primitive.pins
            )
            for candidate in problem.nets
        )
        if (
            drawing_net.is_port
            and bulk_terminals
            and all(
                can_hide_bulk_terminal(problem, terminal, net)
                for terminal in bulk_terminals
            )
            and has_active_peer
        ):
            return True
    same_role_nets = sum(item.role == role for item in problem.nets)
    return same_role_nets == 1


def signal_terminal_counts(problem: SchematicProblem, net: str) -> tuple[int, int]:
    """Return ``(gate_like, diffusion_like)`` terminal counts for ``net``."""

    gate_count = 0
    diffusion_count = 0
    for primitive in problem.primitives:
        for pin in primitive.pins:
            if pin.net != net:
                continue
            if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}:
                if pin.terminal == "g":
                    gate_count += 1
                elif pin.terminal in {"d", "s"}:
                    diffusion_count += 1
            else:
                diffusion_count += 1
    return gate_count, diffusion_count


def prefers_local_labels(problem: SchematicProblem, net: str) -> bool:
    """Return whether publication schematics conventionally label this control.

    A one-device external control and an inverter-generated complementary
    control that only drives transmission devices are good label candidates.
    Repeated logic inputs and state/data networks remain physical wires by
    default, even when they happen to be produced by an inverter.
    """

    try:
        drawing_net = problem.net(net)
    except KeyError:
        return False
    if drawing_net.role != NetRole.SIGNAL:
        return False

    gate_count, diffusion_count = signal_terminal_counts(problem, net)
    if gate_count == 0:
        # Diffusion-only nets normally carry the visible data path.  Replacing
        # them with repeated local labels makes pass-gate trees unreadable.
        return False
    if (
        gate_count >= 2
        and diffusion_count == 2
        and _external_inverter_chain_root(problem, net) is not None
    ):
        return True
    if diffusion_count == 0:
        if not drawing_net.is_port:
            return gate_count >= 2
        if gate_count == 1:
            return True
        return any(
            _inverter_generated_control_source(problem, candidate.name) == net
            for candidate in problem.nets
            if candidate.role == NetRole.SIGNAL and candidate.name != net
        )
    return _inverter_generated_control_source(problem, net) is not None


def supports_hybrid_gate_labels(problem: SchematicProblem, net: str) -> bool:
    """Return whether a port may wire one gate and label remote gate sinks."""

    try:
        drawing_net = problem.net(net)
    except KeyError:
        return False
    gate_count, diffusion_count = signal_terminal_counts(problem, net)
    return (
        drawing_net.role == NetRole.SIGNAL
        and drawing_net.is_port
        and gate_count >= 2
        and diffusion_count == 0
    )


def _inverter_generated_control_source(
    problem: SchematicProblem, net: str
) -> str | None:
    """Return the source net for an inverter-generated TG control, if any."""

    gate_count, _diffusion_count = signal_terminal_counts(problem, net)
    if gate_count < 2:
        return None

    source = _inverter_driver_source(problem, net)
    if source is None:
        return None

    consumers = [
        primitive
        for primitive in problem.primitives
        if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}
        and primitive.net_for("g") == net
    ]
    if not all(
        problem.net(primitive.net_for(terminal)).role == NetRole.SIGNAL
        for primitive in consumers
        for terminal in ("d", "s")
    ):
        return None
    return source


def _external_inverter_chain_root(
    problem: SchematicProblem,
    net: str,
) -> str | None:
    """Return an external root reached through only static inverter stages."""

    current = net
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        source = _inverter_driver_source(problem, current)
        if source is None:
            break
        current = source
    if current in problem.ports and problem.net(current).role == NetRole.SIGNAL:
        return current
    return None


def _inverter_driver_source(problem: SchematicProblem, net: str) -> str | None:
    """Return the common gate net of a rail-connected CMOS inverter driver."""

    _gate_count, diffusion_count = signal_terminal_counts(problem, net)
    if diffusion_count != 2:
        return None

    drivers = [
        primitive
        for primitive in problem.primitives
        if primitive.kind in {DeviceKind.NMOS, DeviceKind.PMOS}
        and any(pin.net == net and pin.terminal in {"d", "s"} for pin in primitive.pins)
    ]
    if len(drivers) != 2 or {item.kind for item in drivers} != {
        DeviceKind.NMOS,
        DeviceKind.PMOS,
    }:
        return None
    source_nets = {item.net_for("g") for item in drivers}
    if len(source_nets) != 1:
        return None

    for primitive in drivers:
        other_endpoints = {primitive.net_for(terminal) for terminal in ("d", "s")} - {
            net
        }
        if len(other_endpoints) != 1:
            return None
        other_role = problem.net(next(iter(other_endpoints))).role
        expected_role = (
            NetRole.POWER if primitive.kind == DeviceKind.PMOS else NetRole.GROUND
        )
        if other_role != expected_role:
            return None
    return next(iter(source_nets))


def infer_port_side(problem: SchematicProblem, net: str) -> PortSide:
    """Infer a conventional side for a port from transistor usage.

    CDL has no direction field.  Gate-used signals are treated as inputs;
    ordinary diffusion outputs go right.  A complementary PMOS/NMOS pair with
    identical diffusion endpoints is recognized as a transmission gate: an
    external endpoint is placed left when the other endpoint is internal, or
    the earlier external endpoint is placed left when both are ports.
    """

    drawing_net = problem.net(net)
    if drawing_net.role == NetRole.POWER:
        return PortSide.TOP
    if drawing_net.role == NetRole.GROUND:
        return PortSide.BOTTOM

    gate_count, _diffusion_count = signal_terminal_counts(problem, net)
    if gate_count > 0 and not _is_complementary_output(problem, net):
        return PortSide.LEFT

    diode_terminals = [
        pin.terminal
        for primitive in problem.primitives
        if primitive.kind == DeviceKind.DIODE
        for pin in primitive.pins
        if pin.net == net
    ]
    if diode_terminals and set(diode_terminals) == {"a"}:
        return PortSide.LEFT
    if diode_terminals and set(diode_terminals) == {"c"}:
        return PortSide.RIGHT

    touching: list[Primitive] = []
    for primitive in problem.primitives:
        if primitive.kind not in {DeviceKind.NMOS, DeviceKind.PMOS}:
            continue
        if any(pin.terminal in {"d", "s"} and pin.net == net for pin in primitive.pins):
            touching.append(primitive)
    if len(touching) == 2 and {primitive.kind for primitive in touching} == {
        DeviceKind.NMOS,
        DeviceKind.PMOS,
    }:
        other_endpoints: list[str] = []
        for primitive in touching:
            endpoints = {
                primitive.net_for("d"),
                primitive.net_for("s"),
            } - {net}
            if len(endpoints) == 1:
                other_endpoints.append(next(iter(endpoints)))
        if len(other_endpoints) == 2 and other_endpoints[0] == other_endpoints[1]:
            other = other_endpoints[0]
            if other not in problem.ports:
                return PortSide.LEFT
            return (
                PortSide.LEFT
                if problem.ports.index(net) < problem.ports.index(other)
                else PortSide.RIGHT
            )
    return PortSide.RIGHT


def _is_complementary_output(problem: SchematicProblem, net: str) -> bool:
    """Return whether ``net`` is driven by a supply-complementary MOS pair.

    A latch output may also drive the gates of its feedback inverter.  Gate use
    therefore cannot by itself turn an externally visible latch state into an
    input port.
    """

    drivers = [
        primitive
        for primitive in problem.primitives
        if primitive.kind in {DeviceKind.PMOS, DeviceKind.NMOS}
        and net in {primitive.net_for("d"), primitive.net_for("s")}
        and any(
            problem.net(other).role
            == (NetRole.POWER if primitive.kind == DeviceKind.PMOS else NetRole.GROUND)
            for other in {primitive.net_for("d"), primitive.net_for("s")} - {net}
        )
    ]
    if {primitive.kind for primitive in drivers} != {
        DeviceKind.PMOS,
        DeviceKind.NMOS,
    }:
        return False
    for pmos in (item for item in drivers if item.kind == DeviceKind.PMOS):
        for nmos in (item for item in drivers if item.kind == DeviceKind.NMOS):
            if pmos.net_for("g") == nmos.net_for("g"):
                return True
    return False

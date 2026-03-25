"""Internal representation (IR) for a flat CDL netlist.

Scope for the first milestone:
- Netlist is a collection of `.SUBCKT ... .ENDS` blocks.
- Each `.SUBCKT` is *flat*: it contains only leaf devices (no hierarchical `X`
  instances).
- Supported leaf devices: NMOS, PMOS, DIODE.
- MOSFET pin order is fixed as D, G, S, B (drain/gate/source/bulk).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal

from beauty_sch.errors import BeautySchInternalError


class DeviceKind(StrEnum):
    """Supported leaf device kinds in the flat CDL subset."""

    NMOS = "NMOS"
    PMOS = "PMOS"
    DIODE = "DIODE"


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Source location span for traceability."""

    file: Path | None = None
    line: int | None = None
    col: int | None = None
    end_line: int | None = None
    end_col: int | None = None

    @classmethod
    def unknown(cls) -> SourceSpan:
        """Return a placeholder span for data not tied to a source file."""

        return cls()


@dataclass(frozen=True, slots=True)
class CdlValue:
    """A raw CDL value token (e.g. '120n', '1', 'nf=2')."""

    raw: str


@dataclass(frozen=True, slots=True)
class MosPins:
    """MOSFET pins in D/G/S/B order."""

    d: str
    g: str
    s: str
    b: str


@dataclass(frozen=True, slots=True)
class DiodePins:
    """Diode pins in anode/cathode order."""

    a: str
    c: str


@dataclass(frozen=True, slots=True)
class MosDevice:
    """A 4-terminal MOSFET leaf device."""

    name: str
    kind: DeviceKind
    pins: MosPins
    model: str
    params: dict[str, CdlValue] = field(default_factory=dict)
    loc: SourceSpan = field(default_factory=SourceSpan.unknown)

    def __post_init__(self) -> None:
        if self.kind not in (DeviceKind.NMOS, DeviceKind.PMOS):
            raise BeautySchInternalError(
                "MosDevice.kind must be DeviceKind.NMOS or DeviceKind.PMOS"
            )


@dataclass(frozen=True, slots=True)
class DiodeDevice:
    """A 2-terminal diode leaf device."""

    name: str
    pins: DiodePins
    model: str
    kind: Literal[DeviceKind.DIODE] = DeviceKind.DIODE
    params: dict[str, CdlValue] = field(default_factory=dict)
    loc: SourceSpan = field(default_factory=SourceSpan.unknown)

    def __post_init__(self) -> None:
        if self.kind != DeviceKind.DIODE:
            raise BeautySchInternalError("DiodeDevice.kind must be DeviceKind.DIODE")


type Device = MosDevice | DiodeDevice


@dataclass(slots=True)
class Subckt:
    """A `.SUBCKT ... .ENDS` block with flat leaf devices."""

    name: str
    ports: list[str]
    devices: list[Device] = field(default_factory=list)
    params: dict[str, CdlValue] = field(default_factory=dict)
    loc: SourceSpan = field(default_factory=SourceSpan.unknown)


@dataclass(slots=True)
class NetlistMetadata:
    """Netlist-level metadata, mostly for traceability."""

    source_files: list[Path] = field(default_factory=list)
    dialect: str | None = None


@dataclass(slots=True)
class Netlist:
    """A parsed flat CDL netlist."""

    subckts: dict[str, Subckt] = field(default_factory=dict)
    global_params: dict[str, CdlValue] = field(default_factory=dict)
    metadata: NetlistMetadata = field(default_factory=NetlistMetadata)

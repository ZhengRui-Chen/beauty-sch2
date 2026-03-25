"""Example CDL device mapping configuration.

This file is safe to commit: it contains no PDK/IP data, only illustrative
model names and parsing rules.
"""

from __future__ import annotations

from beauty_sch.cdl import (
    CdlDeviceMapping,
    DeviceKind,
    LineFormat,
    MappingOptions,
    ModelDef,
    ModelPatternDef,
    PinRole,
)


def example_mapping() -> CdlDeviceMapping:
    """Return a minimal mapping that supports MOSFETs and diodes."""

    mapping = CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            ),
            "D": LineFormat(prefix="D", pin_roles=(PinRole.A, PinRole.C)),
        },
        models={
            "nch": ModelDef(name="nch", kind=DeviceKind.NMOS, allowed_prefixes=("M",)),
            "pch": ModelDef(name="pch", kind=DeviceKind.PMOS, allowed_prefixes=("M",)),
            "dio": ModelDef(name="dio", kind=DeviceKind.DIODE, allowed_prefixes=("D",)),
        },
        model_patterns=[
            ModelPatternDef(
                pattern=r"^n.*", kind=DeviceKind.NMOS, allowed_prefixes=("M",)
            ),
            ModelPatternDef(
                pattern=r"^p.*", kind=DeviceKind.PMOS, allowed_prefixes=("M",)
            ),
        ],
        options=MappingOptions(case_insensitive_model=True),
    )

    return mapping

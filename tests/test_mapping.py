from __future__ import annotations

import pytest

from beauty_sch.cdl import CdlDeviceMapping, DeviceKind, LineFormat, ModelDef, PinRole
from beauty_sch.errors import BeautySchConfigError


def test_validate_rejects_non_normalized_model_keys() -> None:
    mapping = CdlDeviceMapping(
        line_formats={
            "M": LineFormat(
                prefix="M", pin_roles=(PinRole.D, PinRole.G, PinRole.S, PinRole.B)
            )
        },
        models={
            "NCH": ModelDef(name="nch", kind=DeviceKind.NMOS, allowed_prefixes=("M",))
        },
    )
    with pytest.raises(BeautySchConfigError):
        mapping.validate()


def test_get_line_format_returns_none_when_missing() -> None:
    mapping = CdlDeviceMapping()
    assert mapping.get_line_format("M") is None


def test_is_prefix_allowed_enforces_allowed_prefixes() -> None:
    mapping = CdlDeviceMapping(
        models={
            "dio": ModelDef(name="dio", kind=DeviceKind.DIODE, allowed_prefixes=("D",))
        }
    )
    model_def = mapping.get_model_def("dio")
    assert model_def is not None
    assert not mapping.is_prefix_allowed(
        allowed_prefixes=model_def.allowed_prefixes, prefix="M"
    )

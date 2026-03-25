"""Device mapping configuration for CDL parsing.

The parser should not guess device types from instance naming conventions.
Instead, it relies on an external mapping input (e.g. PDK config) that defines:
- How to split a device line by its element prefix (e.g. 'M' has 4 pins).
- How to map a model name (e.g. 'n12ll', 'p12ll') to a concrete device kind.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from beauty_sch.cdl.ir import DeviceKind
from beauty_sch.errors import BeautySchConfigError


class PinRole(StrEnum):
    """Known pin roles for supported devices."""

    D = "D"
    G = "G"
    S = "S"
    B = "B"
    A = "A"
    C = "C"


class ParamStyle(StrEnum):
    """How to interpret the trailing tokens after model."""

    KEY_VALUE = "key_value"


@dataclass(frozen=True, slots=True)
class LineFormat:
    """Describes how to split a CDL device statement line into parts."""

    prefix: str
    pin_roles: tuple[PinRole, ...]
    param_style: ParamStyle = ParamStyle.KEY_VALUE
    model_index_after_name: int | None = None

    def __post_init__(self) -> None:
        if not self.prefix:
            raise BeautySchConfigError("LineFormat.prefix must be non-empty")

        if self.model_index_after_name is not None:
            if self.model_index_after_name < 0:
                raise BeautySchConfigError(
                    "LineFormat.model_index_after_name must be >= 0"
                )
            if self.model_index_after_name < self.pin_count:
                raise BeautySchConfigError(
                    "LineFormat.model_index_after_name must be >= pin_count"
                )

    @property
    def pin_count(self) -> int:
        return len(self.pin_roles)

    @property
    def effective_model_index_after_name(self) -> int:
        return (
            self.model_index_after_name
            if self.model_index_after_name is not None
            else self.pin_count
        )


@dataclass(frozen=True, slots=True)
class ModelDef:
    """Defines the device kind for a given model name."""

    name: str
    kind: DeviceKind
    allowed_prefixes: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class ModelPatternDef:
    """Optional fallback model classification using a regex pattern string."""

    pattern: str
    kind: DeviceKind
    allowed_prefixes: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class MappingOptions:
    """Mapping options that affect matching behavior."""

    case_insensitive_model: bool = True


@dataclass(slots=True)
class CdlDeviceMapping:
    """User-provided mapping input used by the CDL parser."""

    line_formats: dict[str, LineFormat] = field(default_factory=dict)
    models: dict[str, ModelDef] = field(default_factory=dict)
    model_patterns: list[ModelPatternDef] = field(default_factory=list)
    options: MappingOptions = field(default_factory=MappingOptions)

    def normalize_model(self, model: str) -> str:
        """Normalize model names for lookup according to options."""

        return model.lower() if self.options.case_insensitive_model else model

    def validate(self) -> None:
        """Validate mapping consistency.

        Raises:
            BeautySchConfigError: If mapping inputs are inconsistent.
        """

        for key, fmt in self.line_formats.items():
            if not key:
                raise BeautySchConfigError("line_formats contains an empty prefix key")
            if key != fmt.prefix:
                raise BeautySchConfigError(
                    f"line_formats key '{key}' does not match LineFormat.prefix "
                    f"'{fmt.prefix}'"
                )

        for key, model_def in self.models.items():
            expected = self.normalize_model(model_def.name)
            if key != expected:
                raise BeautySchConfigError(
                    f"models key '{key}' does not match normalized model name "
                    f"'{expected}'"
                )

        for pattern_def in self.model_patterns:
            try:
                re.compile(pattern_def.pattern)
            except re.error as exc:
                raise BeautySchConfigError(
                    f"Invalid model pattern regex: {pattern_def.pattern}"
                ) from exc

    def get_line_format(self, prefix: str) -> LineFormat | None:
        """Return the configured `LineFormat` for `prefix`, or `None` if missing."""

        if not prefix:
            raise BeautySchConfigError("prefix must be non-empty")

        return (
            self.line_formats.get(prefix)
            or self.line_formats.get(prefix.upper())
            or self.line_formats.get(prefix.lower())
        )

    def get_model_def(self, model: str) -> ModelDef | None:
        """Return an exact model definition, or `None` if missing."""

        return self.models.get(self.normalize_model(model))

    def match_model_pattern(self, model: str) -> ModelPatternDef | None:
        """Return the first matching model pattern definition, or `None`."""

        normalized = self.normalize_model(model)
        for pattern_def in self.model_patterns:
            if re.match(pattern_def.pattern, normalized) is not None:
                return pattern_def
        return None

    @staticmethod
    def is_prefix_allowed(
        *, allowed_prefixes: tuple[str, ...] | None, prefix: str | None
    ) -> bool:
        """Return whether `prefix` is allowed under `allowed_prefixes`."""

        if allowed_prefixes is None or prefix is None:
            return True
        return (
            prefix in allowed_prefixes
            or prefix.upper() in allowed_prefixes
            or prefix.lower() in allowed_prefixes
        )

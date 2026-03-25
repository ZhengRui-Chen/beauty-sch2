"""CDL parsing exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beauty_sch.cdl.ir import SourceSpan
from beauty_sch.errors import BeautySchError


@dataclass(frozen=True, slots=True)
class CdlErrorDetail:
    """Structured error details that are safe to surface to callers."""

    message: str
    loc: SourceSpan = SourceSpan()
    context: str | None = None

    def format(self) -> str:
        parts: list[str] = [self.message]
        if self.loc.file is not None and self.loc.line is not None:
            col = self.loc.col or 1
            parts.append(f"at {self.loc.file}:{self.loc.line}:{col}")
        elif self.loc.file is not None:
            parts.append(f"in {self.loc.file}")
        if self.context:
            parts.append(f"({self.context})")
        return " ".join(parts)


class CdlError(BeautySchError):
    """Base class for CDL-related failures."""

    def __init__(self, detail: CdlErrorDetail) -> None:
        super().__init__(detail.format())
        self.detail = detail


class CdlParseError(CdlError):
    """Raised for fatal CDL syntax/structure errors."""


class CdlSyntaxError(CdlParseError):
    """Raised for malformed tokens/lines in CDL input."""


class CdlUnsupportedFeatureError(CdlParseError):
    """Raised when the input uses a feature outside the supported subset."""


class CdlIncludeError(CdlParseError):
    """Raised when an include cannot be resolved or read."""

    def __init__(self, *, include_path: Path, detail: CdlErrorDetail) -> None:
        super().__init__(detail)
        self.include_path = include_path


class CdlMappingError(CdlError):
    """Raised when device mapping prevents constructing typed devices."""


class CdlUnknownModelError(CdlMappingError):
    """Raised when a model name is not present in the mapping and is fatal."""

    def __init__(self, *, model: str, detail: CdlErrorDetail) -> None:
        super().__init__(detail)
        self.model = model

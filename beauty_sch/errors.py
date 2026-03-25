"""Project-wide exception hierarchy.

The library should raise typed, domain-specific exceptions so that callers can
catch and handle expected failures (e.g. parse errors) without pattern-matching
strings.
"""

from __future__ import annotations


class BeautySchError(Exception):
    """Base class for all project-defined exceptions."""


class BeautySchConfigError(BeautySchError):
    """Raised when user-provided configuration is invalid."""


class BeautySchInternalError(BeautySchError):
    """Raised when an internal invariant is violated (a bug)."""

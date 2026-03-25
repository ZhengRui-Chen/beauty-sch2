from __future__ import annotations

import logging

from beauty_sch.logging_utils import configure_logging, get_logger


def test_get_logger_namespacing() -> None:
    assert get_logger().name == "beauty_sch"
    assert get_logger("cdl").name == "beauty_sch.cdl"
    assert get_logger("beauty_sch.cdl").name == "beauty_sch.cdl"


def test_configure_logging_is_idempotent() -> None:
    root = logging.getLogger()
    before = len(root.handlers)
    configure_logging(level="INFO")
    after = len(root.handlers)
    configure_logging(level="DEBUG")
    after_again = len(root.handlers)
    assert after_again == after
    assert after >= before

"""Smoke tests for ``utils.logging_config``.

File + console handlers when enabled, a single NullHandler when disabled, and
INFO-only console filtering.
"""

import logging

from pyconvert.utils.logging_config import InfoOnlyFilter, setup_logger


def test_setup_logger_enabled_attaches_file_and_console_handlers(tmp_path):
    """An enabled logger has a file + stream handler and writes a log file."""
    logger = setup_logger("pyconvert_test_enabled", tmp_path, enable_logging=True)

    try:
        assert isinstance(logger, logging.Logger)
        assert logger.level == logging.DEBUG

        handler_types = {type(h) for h in logger.handlers}
        assert logging.FileHandler in handler_types
        assert any(
            isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            for h in logger.handlers
        )

        logger.info("hello")
        log_file = tmp_path / "pyconvert_test_enabled.log"
        assert log_file.exists()
        assert "hello" in log_file.read_text(encoding="utf-8")
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def test_setup_logger_disabled_uses_null_handler(tmp_path):
    """A disabled logger attaches only a NullHandler and writes nothing."""
    logger = setup_logger("pyconvert_test_disabled", tmp_path, enable_logging=False)

    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], logging.NullHandler)


def test_info_only_filter_passes_only_info():
    """InfoOnlyFilter allows INFO records and blocks DEBUG/WARNING/ERROR."""
    info_filter = InfoOnlyFilter()

    def _record(level):
        return logging.LogRecord("n", level, __file__, 1, "msg", None, None)

    assert info_filter.filter(_record(logging.INFO)) is True
    assert info_filter.filter(_record(logging.DEBUG)) is False
    assert info_filter.filter(_record(logging.WARNING)) is False
    assert info_filter.filter(_record(logging.ERROR)) is False

#!/usr/bin/env python3

"""
Logging configuration utilities.

This module defines a custom InfoOnlyFilter for console output and a setup_logger function
that configures loggers with both file and console handlers, or disables logging
entirely.

Typical usage example::

    from pyconvert.utils.logging_config import setup_logger
    logger = setup_logger("MyLogger", Path("./logs"), enable_logging=True)
    logger.info("This is an info message. It will be shown in console and saved to file.")
    logger.debug("This is a debug message. It will be saved to file only.")

    # To disable logging:
    logger = setup_logger("MyLogger", Path("./logs"), enable_logging=False)
    logger.info("This will not be shown or saved anywhere.")

Classes:
  - InfoOnlyFilter: Filters log messages to only allow INFO level logs for console output.

Functions:
  - setup_logger: Sets up a logger with file and console handlers, or disables logging entirely.
"""

import logging
from pathlib import Path

__all__ = ["InfoOnlyFilter", "setup_logger"]


class InfoOnlyFilter(logging.Filter):
    """
    Filters log messages to only allow INFO level logs.
    """

    def filter(self, record):
        """Allow only INFO-level records through; debug and error go to file only."""
        # Only info level logs will pass through this filter (error and debug
        # logs will be written to file only)
        return record.levelno == logging.INFO


def setup_logger(logger_name: str, log_dir: Path, enable_logging: bool = True) -> logging.Logger:
    """
    Sets up a logger with both file and console handlers.
    The logger writes debug level logs to a file and info level logs to the console.

    Args:
        logger_name (str): Name of the logger.
        log_dir (Path): Directory where the log file will be saved.
        enable_logging (bool): If False, disables logging by attaching a NullHandler. Defaults to
            True.

    Returns:
        logging.Logger: Configured logger instance.
    """
    # If logging is disabled, return a logger with NullHandler
    if not enable_logging:
        logger = logging.getLogger(logger_name)
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())
        return logger

    # Create main logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)

    # Remove previous handlers (if set)
    logger.handlers.clear()

    # FileHandler: writes logs to a file
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(f"{log_dir}/{logger_name}.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # StreamHandler: outputs logs to the console
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(message)s"))
    sh.addFilter(InfoOnlyFilter())  # Only allow info level logs to pass through

    logger.addHandler(fh)
    logger.addHandler(sh)

    # Log the directory where logs are saved
    logger.info(f"Logs are saved in: {log_dir}")

    return logger


log_dir = None

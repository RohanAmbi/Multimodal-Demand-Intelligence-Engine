"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : logger.py

Purpose
-------
Creates a single, reusable logger for the entire project.

Instead of every module creating its own logger, every file imports the global
'logger' object from this module.

Example
-------
from src.utils.logger import logger

logger.info("Loading dataset...")
logger.warning("Missing images detected.")
logger.error("Model training failed.")

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# Logging is a cleaner version of print statements. It lets us record INFO,
# WARNING, and ERROR messages in both the terminal and a log file.

import logging
from pathlib import Path

from config import config


def get_logger() -> logging.Logger:
    """
    Creates and configures the project's logger.

    Returns
    -------
    logging.Logger
        A configured logger instance that writes log messages to both
        the console and a log file.

    Notes
    -----
    The logger is created only once. If it already exists, we simply
    return the existing logger. This prevents duplicate log messages.
    """

    # Create (or retrieve) the project's logger.
    # Use one named logger for the whole project.
    logger = logging.getLogger(config.project.project_name)

    # If the logger has already been configured, return it immediately.
    # This prevents multiple handlers from being added if this module
    # is imported several times.
    # If handlers already exist, the logger was configured earlier.
    if logger.hasHandlers():
        return logger

    # Set the minimum logging level.
    # Only messages at this level or above will be recorded.
    logger.setLevel(config.logging.log_level)

    # Prevent messages from being forwarded to Python's root logger.
    logger.propagate = False

    # ------------------------------------------------------------------
    # Create logs directory if it does not already exist.
    # ------------------------------------------------------------------
    config.paths.logs.mkdir(parents=True, exist_ok=True)

    # Complete path of the log file.
    log_file = config.paths.logs / config.logging.log_file

    # ------------------------------------------------------------------
    # Create formatter.
    # Every log message will follow this format.
    # ------------------------------------------------------------------
    # The formatter controls how each log line will look.
    formatter = logging.Formatter(
        fmt=config.logging.log_format,
        datefmt=config.logging.date_format,
    )

    # ------------------------------------------------------------------
    # File Handler
    # Writes log messages to project.log
    # ------------------------------------------------------------------
    if config.logging.save_to_file:

        file_handler = logging.FileHandler(
            filename=log_file,
            encoding="utf-8",
        )

        file_handler.setLevel(config.logging.log_level)

        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    # ------------------------------------------------------------------
    # Console Handler
    # Displays log messages in the terminal.
    # ------------------------------------------------------------------
    if config.logging.console_output:

        console_handler = logging.StreamHandler()

        console_handler.setLevel(config.logging.log_level)

        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)

    return logger


# =============================================================================
# Global Logger
# =============================================================================
#
# Every module should import this object instead of creating
# a new logger.
#
# Example
#
# from src.utils.logger import logger
#
# logger.info("Pipeline started.")
#
# =============================================================================

# Create the global logger object used by the rest of the project.
logger = get_logger()

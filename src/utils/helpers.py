"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : helpers.py

Purpose
-------
Contains generic utility functions that are reused across multiple modules.

These functions are intentionally independent of any specific machine learning
task. They provide common functionality such as reproducibility, timestamps,
and simple file utilities.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# Helper functions are small reusable tools. They should stay general so many
# project files can import them without creating circular dependencies.

import random
from datetime import datetime
from pathlib import Path

import numpy as np

from config import config
from src.utils.logger import logger



# =============================================================================
# Timestamp
# =============================================================================

def get_timestamp() -> str:
    """
    Generate a timestamp.

    Returns
    -------
    str
        Current timestamp in YYYYMMDD_HHMMSS format.

    Example
    -------
    20260726_143512
    """

    # strftime formats the current date/time into a filename-friendly string.
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# =============================================================================
# File Counter
# =============================================================================

def get_file_count(
    directory: Path,
    extensions: tuple[str, ...] | None = None,
) -> int:
    """
    Count files inside a directory.

    Parameters
    ----------
    directory : Path
        Directory to search.

    extensions : tuple[str, ...] | None
        File extensions to include.
        Example:
            (".jpg", ".png")

        If None, every file is counted.

    Returns
    -------
    int
        Number of matching files.
    """

    # If the folder does not exist, there are no files to count.
    if not directory.exists():
        return 0

    # When extensions is None, count every direct file in the folder.
    if extensions is None:
        return sum(
            file.is_file()
            for file in directory.iterdir()
        )

    return sum(
        file.is_file()
        and file.suffix.lower() in extensions
        for file in directory.iterdir()
    )




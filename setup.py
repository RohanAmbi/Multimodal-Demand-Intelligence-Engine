"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : setup.py

Purpose
-------
Initializes the project environment before the ML pipeline starts.

Responsibilities
----------------
1. Create required project directories.
2. Verify the project structure.
3. Validate the dataset structure.
4. Display a setup summary.

This file should be executed once before running the pipeline or can be
called automatically from main.py.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# Run this file when you want to prepare the project folders and check whether
# the expected project and dataset files are available.

from pathlib import Path

from config import config
from src.utils.logger import logger
import random

import numpy as np


class ProjectSetup:
    """
    Handles initialization of the entire project.

    Instead of placing setup logic throughout the project, all startup
    tasks are centralized in this class.
    """

    def __init__(self) -> None:
        """
        Store commonly used paths.

        This avoids repeatedly typing
        config.paths.<something>
        throughout the class.
        """

        # Keep a shorter reference to all configured paths.
        self.paths = config.paths

    # -------------------------------------------------------------------------
    # Create Project Directories
    # -------------------------------------------------------------------------

    def create_directories(self) -> None:
        """
        Create all required project folders.

        Existing folders are left untouched.

        Missing folders are created automatically.
        """

        logger.info("Creating project directories...")

        # These are all folders the project expects to use later.
        directories = [
            self.paths.data,
            self.paths.raw_data,
            self.paths.processed_data,
            self.paths.synthetic_data,
            self.paths.embeddings,
            self.paths.interim,
            self.paths.models,
            self.paths.reports,
            self.paths.figures,
            self.paths.metrics,
            self.paths.validation_reports,
            self.paths.logs,
            self.paths.mlruns,
        ]

        for directory in directories:

            # mkdir(..., exist_ok=True) creates the folder only if it is missing.
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            logger.info("Directory ready: %s", directory)

    # -------------------------------------------------------------------------
    # Validate Project Structure
    # -------------------------------------------------------------------------

    def validate_project_structure(self) -> bool:
        """
        Check whether important project files exist.

        Returns
        -------
        bool
            True if every required file exists.
            False otherwise.
        """

        logger.info("Validating project structure...")

        # These root-level files should exist in a complete project setup.
        required_files = [
            self.paths.project_root / "config.py",
            self.paths.project_root / "main.py",
            self.paths.project_root / "requirements.txt",
            self.paths.project_root / "README.md",
        ]

        # We start with PASS and change it to FAIL if anything is missing.
        validation_success = True

        for file_path in required_files:

            if file_path.exists():

                logger.info("Found: %s", file_path.name)

            else:

                logger.error("Missing: %s", file_path.name)

                validation_success = False

        return validation_success

    # -------------------------------------------------------------------------
    # Validate Dataset Structure
    # -------------------------------------------------------------------------

    def validate_dataset(self) -> bool:
        """
        Validate the expected dataset structure.

        Expected Structure
        ------------------

        data/
            raw/
                images/
                styles.csv

        Returns
        -------
        bool
            True if the dataset structure is valid.
            False otherwise.
        """

        logger.info("Validating dataset structure...")

        dataset_valid = True

        # Build the expected dataset paths from config.py.
        image_directory = self.paths.raw_data / config.dataset.image_folder

        # The raw Kaggle metadata is styles.csv; filtered_styles.csv is a
        # processed output and lives in data/processed/, not data/raw/.
        metadata_file = self.paths.raw_data / config.dataset.raw_metadata_file

        # -------------------------------------------------------------
        # Check images directory
        # -------------------------------------------------------------

        if image_directory.exists() and image_directory.is_dir():

            logger.info("Images directory found.")

            # Count files whose extension matches the allowed image formats.
            image_count = sum(
                1
                for file in image_directory.iterdir()
                if file.suffix.lower()
                in config.dataset.valid_extensions
            )

            logger.info(
                "Total images found: %d",
                image_count,
            )

            if image_count == 0:

                logger.warning(
                    "Images directory exists but contains no valid images."
                )

        else:

            logger.error("Images directory not found.")

            dataset_valid = False

        # -------------------------------------------------------------
        # Check metadata file
        # -------------------------------------------------------------

        if metadata_file.exists():

            logger.info("Metadata file found.")

        else:

            logger.error("Metadata file not found.")

            dataset_valid = False

        return dataset_valid

    # -------------------------------------------------------------------------
    # Display Setup Summary
    # -------------------------------------------------------------------------

    def display_summary(
        self,
        project_valid: bool,
        dataset_valid: bool,
    ) -> None:
        """
        Display a summary of the setup process.
        """

        logger.info("=" * 60)

        logger.info("PROJECT SETUP SUMMARY")

        logger.info("=" * 60)

        logger.info(
            "Project : %s",
            config.project.project_name,
        )

        logger.info(
            "Version : %s",
            config.project.version,
        )

        logger.info(
            "Project Structure : %s",
            "PASS" if project_valid else "FAIL",
        )

        logger.info(
            "Dataset Validation : %s",
            "PASS" if dataset_valid else "FAIL",
        )

        logger.info("=" * 60)

    # -------------------------------------------------------------------------
    # Run Complete Setup
    # -------------------------------------------------------------------------

    def run(self) -> bool:
        """
        Execute the complete setup process.

        Returns
        -------
        bool
            True if setup completed successfully.
        """

        logger.info("Starting project setup...")

        self.create_directories()

        project_valid = self.validate_project_structure()

        dataset_valid = self.validate_dataset()

        self.display_summary(
            project_valid,
            dataset_valid,
        )

        # Setup passes only when both project files and dataset files are valid.
        setup_success = project_valid and dataset_valid

        if setup_success:

            logger.info("Project setup completed successfully.")

        else:

            logger.warning(
                "Project setup completed with validation issues."
            )

        return setup_success

    def initialize_random_seed(self) -> None:
        """
        Initialize all random number generators used by the project.

        This ensures reproducible experiments.
        """

        # Seed Python random and NumPy random so experiments are repeatable.
        random.seed(config.project.random_seed)

        np.random.seed(config.project.random_seed)

        logger.info(
            "Random seed initialized to %d.",
            config.project.random_seed,
        )

# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":

    setup = ProjectSetup()

    setup.run()

"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : dataset_validator.py

Purpose
-------
Validates the integrity of the downloaded Fashion Product Images dataset
before it is used in the machine learning pipeline.

The validator checks:

1. Metadata file
2. Image folder
3. Required columns
4. Missing values
5. Duplicate product IDs
6. Missing images
7. Corrupted images

The validator DOES NOT modify the dataset.
It only reports potential issues.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# This file checks whether the downloaded dataset looks usable before we train
# models on it. It should report problems, not modify or delete data.

from pathlib import Path

import pandas as pd
from PIL import Image

from config import config
from src.utils.logger import logger


class DatasetValidator:
    """
    Validates the Fashion Product Images dataset.

    The validator performs a series of quality checks before the
    dataset enters the preprocessing and feature engineering stages.
    """

    def __init__(self) -> None:
        """
        Initialize dataset paths and validation state.
        """

        # ------------------------------------------------------------------
        # Dataset paths
        # ------------------------------------------------------------------

        # Start from data/raw because Kaggle files are downloaded there.
        self.raw_data_dir = config.paths.raw_data

        self.metadata_path = (
            self.raw_data_dir /
            config.dataset.raw_metadata_file
        )

        self.image_folder = (
            self.raw_data_dir /
            config.dataset.image_folder
        )

        # ------------------------------------------------------------------
        # Required columns
        # ------------------------------------------------------------------

        # These are the columns we expect in styles.csv for this Kaggle dataset.
        self.required_columns = {
            "id",
            "gender",
            "masterCategory",
            "subCategory",
            "articleType",
            "baseColour",
            "season",
            "year",
            "usage",
            "productDisplayName",
        }

        # ------------------------------------------------------------------
        # Validation state
        # ------------------------------------------------------------------

        # This will hold the pandas DataFrame after styles.csv is loaded.
        self.metadata = None

        # Each entry stores: check name, passed flag, and severity.
        self.validation_results: list[dict[str, object]] = []

    # ==================================================================
    # Helper
    # ==================================================================

    def _record_result(
        self,
        check_name: str,
        passed: bool,
        severity: str = "error",
    ) -> None:
        """
        Store one validation outcome for the final summary.
        """

        self.validation_results.append(
            {
                "check": check_name,
                "passed": passed,
                "severity": severity,
            }
        )

    def _find_image_path(self, product_id: object) -> Path | None:
        """
        Return the first matching image path for a product ID, if any.
        """

        for extension in config.dataset.valid_extensions:

            image_path = self.image_folder / f"{product_id}{extension}"

            if image_path.exists():
                return image_path

        return None

    # ==================================================================
    # Metadata Validation
    # ==================================================================

    def load_metadata(self) -> bool:
        """
        Load the metadata CSV.

        Returns
        -------
        bool
            True if metadata is successfully loaded.
            False otherwise.
        """

        logger.info("Loading metadata file...")

        if not self.metadata_path.exists():

            logger.error(
                f"Metadata file not found:\n{self.metadata_path}"
            )
            self._record_result("load_metadata", False)
            return False

        try:

            # pandas reads the CSV into a DataFrame, which is like a table in Python.
            self.metadata = pd.read_csv(
                self.metadata_path,
                low_memory=False,
                on_bad_lines="skip",
            )

            logger.info(
                f"Loaded {len(self.metadata):,} metadata records."
            )
            self._record_result("load_metadata", True)
            return True

        except Exception as error:

            logger.exception(
                f"Unable to read metadata file.\n{error}"
            )
            self._record_result("load_metadata", False)
            return False

    # ==================================================================
    # Metadata File Checks
    # ==================================================================

    def validate_metadata(self) -> bool:
        """
        Validate the metadata dataframe.

        Returns
        -------
        bool
            True if the metadata passes the basic checks.
        """

        logger.info("Validating metadata...")

        if self.metadata is None:

            logger.error("Metadata has not been loaded.")
            self._record_result("validate_metadata", False)
            return False

        if self.metadata.empty:

            logger.error("Metadata file is empty.")
            self._record_result("validate_metadata", False)
            return False

        logger.info("Metadata validation passed.")
        self._record_result("validate_metadata", True)
        return True

    # ==================================================================
    # Image Folder Checks
    # ==================================================================

    def validate_image_folder(self) -> bool:
        """
        Validate the image directory.

        Returns
        -------
        bool
            True if the folder exists and contains images.
        """

        logger.info("Validating image folder...")

        if not self.image_folder.exists():

            logger.error(
                f"Image folder not found:\n{self.image_folder}"
            )
            self._record_result("validate_image_folder", False)
            return False

        image_files = []

        # Collect all supported image formats.
        for extension in config.dataset.valid_extensions:

            image_files.extend(
                self.image_folder.glob(f"*{extension}")
            )

        if len(image_files) == 0:

            logger.error(
                "No images found inside the image folder."
            )
            self._record_result("validate_image_folder", False)
            return False

        logger.info(
            f"Found {len(image_files):,} images."
        )
        self._record_result("validate_image_folder", True)
        return True

    # ==================================================================
    # Required Column Validation
    # ==================================================================

    def validate_required_columns(self) -> bool:
        """
        Verify that all required columns exist in the metadata.

        Returns
        -------
        bool
            True if every required column is present.
        """

        logger.info("Validating required columns...")

        # Convert columns to a set so we can easily find missing column names.
        available_columns = set(self.metadata.columns)

        missing_columns = (
            self.required_columns -
            available_columns
        )

        if missing_columns:

            logger.error(
                "Missing required columns:\n"
                f"{sorted(missing_columns)}"
            )
            self._record_result("validate_required_columns", False)
            return False

        logger.info("All required columns are present.")
        self._record_result("validate_required_columns", True)
        return True

    # ==================================================================
    # Missing Value Validation
    # ==================================================================

    def validate_missing_values(self) -> bool:
        """
        Count missing values in every column.

        Missing values are reported as warnings because
        they can often be handled during preprocessing.

        Returns
        -------
        bool
            Always True.
        """

        logger.info("Checking for missing values...")

        # Count blank/null values column by column.
        missing_values = (
            self.metadata
            .isnull()
            .sum()
        )

        missing_columns = (
            missing_values[
                missing_values > 0
            ]
        )

        if missing_columns.empty:

            logger.info("No missing values found.")
            self._record_result(
                "validate_missing_values",
                True,
                severity="info",
            )

        else:

            logger.warning(
                "Missing values detected:"
            )

            for column, count in missing_columns.items():

                logger.warning(
                    f"{column:<20} : {count:,}"
                )

            self._record_result(
                "validate_missing_values",
                True,
                severity="warning",
            )

        return True

    # ==================================================================
    # Duplicate Product ID Validation
    # ==================================================================

    def validate_duplicate_ids(self) -> bool:
        """
        Check for duplicate product IDs.

        Duplicate IDs are treated as warnings because
        they may be removed during preprocessing.

        Returns
        -------
        bool
            Always True.
        """

        logger.info("Checking for duplicate product IDs...")

        # duplicated() marks repeated product IDs; sum() counts how many repeats exist.
        duplicate_count = (
            self.metadata["id"]
            .duplicated()
            .sum()
        )

        if duplicate_count == 0:

            logger.info(
                "No duplicate product IDs found."
            )
            self._record_result(
                "validate_duplicate_ids",
                True,
                severity="info",
            )

        else:

            logger.warning(
                f"Found {duplicate_count:,} duplicate IDs."
            )
            self._record_result(
                "validate_duplicate_ids",
                True,
                severity="warning",
            )

        return True

    # ==================================================================
    # Image Validation
    # ==================================================================

    def validate_images(self) -> bool:
        """
        Verify that every metadata record has a corresponding image.

        Missing images are treated as warnings because
        this dataset is known to contain some missing files.

        Returns
        -------
        bool
            Always True.
        """

        logger.info("Validating image availability...")

        missing_images = 0

        # Each product image is expected to be named like <id>.jpg, for example 15970.jpg.
        for product_id in self.metadata["id"]:

            if self._find_image_path(product_id) is None:
                missing_images += 1

        if missing_images == 0:

            logger.info(
                "All metadata records have matching images."
            )
            self._record_result(
                "validate_images",
                True,
                severity="info",
            )

        else:

            logger.warning(
                f"{missing_images:,} products do not have images."
            )
            self._record_result(
                "validate_images",
                True,
                severity="warning",
            )

        return True

    # ==================================================================
    # Corrupt Image Validation
    # ==================================================================

    def validate_corrupt_images(self) -> bool:
        """
        Open existing product images and check for corruption / tiny sizes.

        Returns
        -------
        bool
            True if no blocking corrupt-image issues were found.
            False when corrupt images are found and allow_corrupt_images
            is False in config.
        """

        logger.info("Checking for corrupted images...")

        corrupt_count = 0
        undersized_count = 0
        checked_count = 0

        min_width = config.dataset.minimum_image_width
        min_height = config.dataset.minimum_image_height

        for product_id in self.metadata["id"]:

            image_path = self._find_image_path(product_id)

            # Skip products that already failed the missing-image check.
            if image_path is None:
                continue

            checked_count += 1

            try:

                with Image.open(image_path) as image:

                    # verify() detects many truncated/corrupt files.
                    image.verify()

                # verify() closes the file handle, so reopen for size checks.
                with Image.open(image_path) as image:

                    width, height = image.size

                if width < min_width or height < min_height:
                    undersized_count += 1

            except Exception:

                corrupt_count += 1

            if checked_count % 5000 == 0:
                logger.info(
                    "Checked %d images for corruption...",
                    checked_count,
                )

        if corrupt_count == 0 and undersized_count == 0:

            logger.info(
                "No corrupted or undersized images found "
                f"among {checked_count:,} checked files."
            )
            self._record_result(
                "validate_corrupt_images",
                True,
                severity="info",
            )
            return True

        if corrupt_count > 0:
            logger.warning(
                f"Found {corrupt_count:,} corrupted images."
            )

        if undersized_count > 0:
            logger.warning(
                f"Found {undersized_count:,} images smaller than "
                f"{min_width}x{min_height}."
            )

        # Config decides whether corrupt images block the pipeline.
        if config.dataset.allow_corrupt_images:

            self._record_result(
                "validate_corrupt_images",
                True,
                severity="warning",
            )
            return True

        self._record_result("validate_corrupt_images", False)
        return False

    # ==================================================================
    # Summary
    # ==================================================================

    def display_summary(self, overall_success: bool) -> None:
        """
        Print a short validation summary from recorded results.
        """

        logger.info("=" * 60)
        logger.info("DATASET VALIDATION SUMMARY")
        logger.info("=" * 60)

        for result in self.validation_results:

            status = "PASS" if result["passed"] else "FAIL"
            logger.info(
                "%-28s : %s (%s)",
                result["check"],
                status,
                result["severity"],
            )

        logger.info(
            "Overall validation : %s",
            "PASS" if overall_success else "FAIL",
        )
        logger.info("=" * 60)

    # ==================================================================
    # Run Complete Validation
    # ==================================================================

    def run(self) -> bool:
        """
        Execute every validation check in order.

        Returns
        -------
        bool
            True if all blocking checks passed.
        """

        logger.info("=" * 60)
        logger.info("Starting dataset validation...")
        logger.info("=" * 60)

        self.validation_results = []

        # Blocking checks: stop early if metadata or images are unusable.
        if not self.load_metadata():
            self.display_summary(False)
            return False

        if not self.validate_metadata():
            self.display_summary(False)
            return False

        if not self.validate_image_folder():
            self.display_summary(False)
            return False

        if not self.validate_required_columns():
            self.display_summary(False)
            return False

        # Soft checks: report issues, then continue.
        self.validate_missing_values()
        self.validate_duplicate_ids()
        self.validate_images()

        corrupt_ok = self.validate_corrupt_images()

        # Overall success requires every recorded hard failure to be absent.
        blocking_failed = any(
            (not result["passed"]) and result["severity"] == "error"
            for result in self.validation_results
        )

        overall_success = (not blocking_failed) and corrupt_ok

        self.display_summary(overall_success)

        if overall_success:
            logger.info("Dataset validation completed successfully.")
        else:
            logger.warning(
                "Dataset validation completed with blocking issues."
            )

        return overall_success


# ======================================================================
# Entry Point
# ======================================================================

if __name__ == "__main__":

    validator = DatasetValidator()

    validator.run()

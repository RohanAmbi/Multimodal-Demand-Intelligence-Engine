"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : download_dataset.py

Purpose
-------
Downloads and extracts the Fashion Product Images dataset from Kaggle.

Workflow
--------
1. Load Kaggle credentials
2. Authenticate with Kaggle
3. Check whether dataset already exists
4. Download dataset ZIP
5. Extract ZIP archive
6. Delete ZIP (optional)

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# This file talks to Kaggle, downloads one ZIP file, extracts it into data/raw,
# and optionally removes the ZIP after extraction.

import os
import zipfile
from pathlib import Path

from dotenv import load_dotenv

from config import config
from src.utils.logger import logger


class DatasetDownloader:
    """
    Downloads and extracts the Kaggle dataset.
    """

    def __init__(self) -> None:

        # data/raw is where the dataset ZIP and extracted files should live.
        self.raw_data_dir = config.paths.raw_data

        self.dataset_name = config.dataset.kaggle_dataset

        # Kaggle saves the ZIP using the dataset slug.
        dataset_slug = self.dataset_name.split("/")[-1]

        self.zip_file = (
            self.raw_data_dir /
            f"{dataset_slug}.zip"
        )


    # ------------------------------------------------------------------ #
    # Authentication
    # ------------------------------------------------------------------ #

    def authenticate(self) -> None:
        """
        Authenticate with Kaggle.
        """

        # Kaggle credentials are read from C:\\Users\\<you>\\.kaggle\\.env.
        env_path = Path.home() / ".kaggle" / ".env"

        if not env_path.exists():
            raise FileNotFoundError(
                f"Kaggle credential file not found:\n{env_path}"
            )

        logger.info("Loading Kaggle credentials...")

        # load_dotenv puts KAGGLE_USERNAME and KAGGLE_KEY into environment variables.
        load_dotenv(env_path)

        username = os.getenv("KAGGLE_USERNAME")
        key = os.getenv("KAGGLE_KEY")

        if not username or not key:
            raise EnvironmentError(
                "Kaggle credentials are missing."
            )

        logger.info("Authenticating with Kaggle...")

        # Import after loading credentials: this Kaggle package authenticates
        # during import and otherwise searches only for kaggle.json.
        from kaggle.api.kaggle_api_extended import KaggleApi

        # Create the client only after loading the credentials so the
        # Kaggle API can read KAGGLE_USERNAME and KAGGLE_KEY.
        self.api = KaggleApi()

        self.api.authenticate()

        logger.info("Authentication successful.")

    # ------------------------------------------------------------------ #
    # Dataset Check
    # ------------------------------------------------------------------ #

    def dataset_exists(self) -> bool:
        """
        Check whether the required dataset files already exist.
        """

        metadata_file = (
            self.raw_data_dir /
            config.dataset.raw_metadata_file
        )

        image_folder = (
            self.raw_data_dir /
            config.dataset.image_folder
        )

        return (
            metadata_file.exists()
            and image_folder.exists()
        )

    # ------------------------------------------------------------------ #
    # Download
    # ------------------------------------------------------------------ #

    def download(self) -> None:
        """
        Download the dataset ZIP from Kaggle.
        """

        logger.info("Downloading dataset...")

        # Kaggle downloads the full dataset as one ZIP file.
        self.api.dataset_download_files(
            dataset=self.dataset_name,
            path=self.raw_data_dir,
            unzip=False,
        )

        logger.info("Download completed.")

    # ------------------------------------------------------------------ #
    # Extract
    # ------------------------------------------------------------------ #

    def extract(self) -> None:
        """
        Extract the downloaded ZIP archive.
        """

        logger.info("Extracting dataset...")

        # Open the ZIP in read mode and extract every file inside it.
        with zipfile.ZipFile(self.zip_file, "r") as zip_ref:
            zip_ref.extractall(self.raw_data_dir)

        logger.info("Extraction completed.")

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #

    def cleanup(self) -> None:
        """
        Delete the ZIP archive after extraction.
        """

        if (
            config.dataset.delete_zip_after_extract
            and self.zip_file.exists()
        ):

            logger.info("Removing ZIP archive...")

            self.zip_file.unlink()

            logger.info("ZIP archive removed.")

    # ------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """
        Execute the complete download pipeline.
        """

        logger.info("=" * 60)
        logger.info("Starting dataset download...")
        logger.info("=" * 60)

        self.raw_data_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # If both styles.csv and images/ already exist, there is no need to download.
        if self.dataset_exists():

            logger.info(
                "Dataset already exists. Skipping download."
            )

            return

        self.authenticate()

        self.download()

        self.extract()

        self.cleanup()

        logger.info("Dataset is ready for use.")


if __name__ == "__main__":

    downloader = DatasetDownloader()

    downloader.run()

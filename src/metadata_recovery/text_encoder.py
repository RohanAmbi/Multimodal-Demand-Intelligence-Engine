"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : text_encoder.py

Purpose
-------
Generate semantic text embeddings for product descriptions using the
Sentence Transformer model: all-MiniLM-L6-v2.

Input
-----
filtered_styles.csv  (data/processed)
    productDisplayName

Output
------
text_embeddings.npz
    product_ids
    embeddings

Workflow
--------
Product Description
        |
        v
Sentence Transformer
(all-MiniLM-L6-v2)
        |
        v
384-dimensional embedding
        |
        v
Save embedding + product ID

The model is used as an embedding model.
It is NOT being used as a generative LLM.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# Text embeddings are numeric representations of text. Similar product names
# should produce similar vectors, which helps later models compare products.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from config import config
from src.utils.logger import logger


class TextEncoder:
    """
    Generates semantic embeddings from product descriptions.

    The encoder uses all-MiniLM-L6-v2, a lightweight Transformer
    sentence-embedding model suitable for CPU-based processing.
    """

    def __init__(self) -> None:
        """
        Prepare the metadata path, compute device, and text embedding model.
        """

        logger.info("Initializing text encoder...")

        # Use the filtered metadata created by prepare_metadata.py.
        # This file keeps only articleType classes with enough products.
        self.metadata_path = (
            config.paths.processed_data /
            config.dataset.metadata_file
        )

        # Use GPU if available; otherwise use CPU.
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        logger.info("Using device: %s", self.device)

        # Keep the model name in config.py so it is easy to change later.
        self.model_name = config.metadata.sentence_transformer

        logger.info("Loading model: %s", self.model_name)

        # SentenceTransformer downloads/loads the pretrained model and prepares
        # it for embedding sentences or product descriptions.
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        logger.info("Text encoder initialized successfully.")

    # ==================================================================
    # Load Product Metadata
    # ==================================================================

    def load_product_data(self) -> pd.DataFrame:
        """
        Load product IDs and product descriptions from filtered_styles.csv.

        Returns
        -------
        pd.DataFrame
            DataFrame containing product IDs and product descriptions.
        """

        logger.info("Loading product metadata...")

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found:\n"
                f"{self.metadata_path}"
            )

        # Read filtered_styles.csv into a pandas DataFrame.
        # A DataFrame is like an Excel table inside Python.
        metadata = pd.read_csv(
            self.metadata_path,
            low_memory=False,
        )

        # We only need product ID and productDisplayName for text embeddings.
        required_columns = [
            "id",
            "productDisplayName",
        ]

        # Check whether the filtered metadata contains every column we need.
        missing_columns = [
            column
            for column in required_columns
            if column not in metadata.columns
        ]

        if missing_columns:
            raise ValueError(
                "Required columns are missing from "
                f"{self.metadata_path.name}: {missing_columns}"
            )

        # Keep only the columns needed by this encoder.
        product_data = metadata[required_columns].copy()

        # Remove rows where the product description is missing.
        # Missing text cannot be converted into a meaningful text embedding.
        product_data = product_data.dropna(
            subset=["productDisplayName"]
        )

        # Convert descriptions to strings and remove extra spaces at both ends.
        product_data["productDisplayName"] = (
            product_data["productDisplayName"]
            .astype(str)
            .str.strip()
        )

        # Remove descriptions that became empty after trimming whitespace.
        product_data = product_data[
            product_data["productDisplayName"] != ""
        ]

        logger.info(
            "Loaded %d products with valid descriptions.",
            len(product_data),
        )

        return product_data

    # ==================================================================
    # Generate Text Embeddings
    # ==================================================================

    def generate_embeddings(
        self,
        product_data: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate semantic embeddings for product descriptions.

        Parameters
        ----------
        product_data : pd.DataFrame
            DataFrame containing product IDs and descriptions.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Product IDs and corresponding text embeddings.
        """

        logger.info("Generating text embeddings...")

        # Convert product IDs to strings so they match image filenames later.
        product_ids = (
            product_data["id"]
            .astype(str)
            .to_numpy()
        )

        # SentenceTransformer expects a list of text strings.
        descriptions = (
            product_data["productDisplayName"]
            .tolist()
        )

        # SentenceTransformer handles tokenization, batching, and conversion into
        # dense semantic vectors. normalize_embeddings=True makes vector
        # comparisons easier later because all vectors have unit length.
        embeddings = self.model.encode(
            descriptions,
            batch_size=config.metadata.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=config.metadata.normalize_embeddings,
        )

        logger.info(
            "Generated embeddings with shape: %s",
            embeddings.shape,
        )

        return product_ids, embeddings

    # ==================================================================
    # Save Embeddings
    # ==================================================================

    def save_embeddings(
        self,
        product_ids: np.ndarray,
        embeddings: np.ndarray,
    ) -> Path:
        """
        Save product IDs and text embeddings to disk.

        Parameters
        ----------
        product_ids : np.ndarray
            Product IDs corresponding to each embedding.

        embeddings : np.ndarray
            Text embedding matrix.

        Returns
        -------
        Path
            Path of the saved embedding file.
        """

        output_dir = config.paths.embeddings

        # Create data/embeddings if it does not already exist.
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = output_dir / "text_embeddings.npz"

        # Save both arrays together so every embedding can be mapped back to its
        # original product ID.
        np.savez_compressed(
            output_path,
            product_ids=product_ids,
            embeddings=embeddings,
        )

        logger.info("Text embeddings saved to:\n%s", output_path)

        return output_path

    # ==================================================================
    # Run Complete Pipeline
    # ==================================================================

    def run(self) -> Path:
        """
        Execute the complete text embedding pipeline.

        Returns
        -------
        Path
            Path to the saved text embedding file.
        """

        logger.info("=" * 60)
        logger.info("Starting text embedding pipeline...")
        logger.info("=" * 60)

        # Step 1: Load product IDs and product names from filtered_styles.csv.
        product_data = self.load_product_data()

        if product_data.empty:
            raise ValueError(
                "No valid product descriptions were found."
            )

        # Step 2: Convert product descriptions into numeric vectors.
        product_ids, embeddings = self.generate_embeddings(product_data)

        # Step 3: Save vectors to data/embeddings/text_embeddings.npz.
        output_path = self.save_embeddings(
            product_ids,
            embeddings,
        )

        logger.info("=" * 60)
        logger.info("Text embedding pipeline completed.")
        logger.info("=" * 60)

        return output_path


# ======================================================================
# Entry Point
# ======================================================================

if __name__ == "__main__":

    encoder = TextEncoder()

    encoder.run()


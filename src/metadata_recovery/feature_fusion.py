"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : feature_fusion.py

Purpose
-------
Combines image and text embeddings into a single multimodal representation.

Image embeddings:
    ResNet50 → 2048 dimensions

Text embeddings:
    all-MiniLM-L6-v2 → 384 dimensions

Fusion:
    2048 + 384 → 2432-dimensional multimodal representation

The embeddings are matched using product_id so that the image and text
representation always belong to the same product.

===============================================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import config
from src.utils.logger import logger


class FeatureFusion:
    """
    Aligns and combines image and text embeddings.
    """

    def __init__(self) -> None:

        logger.info("Initializing feature fusion...")

        self.image_embedding_path = (
            config.paths.embeddings /
            "image_embeddings.npz"
        )

        self.text_embedding_path = (
            config.paths.embeddings /
            "text_embeddings.npz"
        )

        self.image_embedding_size = (
            config.metadata.image_embedding_size
        )

        self.text_embedding_size = (
            config.metadata.text_embedding_size
        )

        logger.info(
            f"Expected image embedding size: "
            f"{self.image_embedding_size}"
        )

        logger.info(
            f"Expected text embedding size: "
            f"{self.text_embedding_size}"
        )

    def load_embeddings(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load image and text embeddings from disk.
        """

        logger.info("Loading image embeddings...")

        if not self.image_embedding_path.exists():

            raise FileNotFoundError(
                f"Image embeddings not found:\n"
                f"{self.image_embedding_path}"
            )

        image_data = np.load(
            self.image_embedding_path,
            allow_pickle=True,
        )

        image_product_ids = (
            image_data["product_ids"]
        )

        image_embeddings = (
            image_data["embeddings"]
        )

        logger.info(
            f"Loaded {len(image_product_ids):,} "
            "image embeddings."
        )

        logger.info("Loading text embeddings...")

        if not self.text_embedding_path.exists():

            raise FileNotFoundError(
                f"Text embeddings not found:\n"
                f"{self.text_embedding_path}"
            )

        text_data = np.load(
            self.text_embedding_path,
            allow_pickle=True,
        )

        text_product_ids = (
            text_data["product_ids"]
        )

        text_embeddings = (
            text_data["embeddings"]
        )

        logger.info(
            f"Loaded {len(text_product_ids):,} "
            "text embeddings."
        )

        return (
            image_product_ids,
            image_embeddings,
            text_product_ids,
            text_embeddings,
        )

    def align_embeddings(
        self,
        image_product_ids: np.ndarray,
        image_embeddings: np.ndarray,
        text_product_ids: np.ndarray,
        text_embeddings: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Align image and text embeddings using product IDs.
        """

        logger.info(
            "Aligning image and text embeddings..."
        )

        image_ids = (
            image_product_ids.astype(str)
        )

        text_ids = (
            text_product_ids.astype(str)
        )

        text_index = {
            product_id: index
            for index, product_id
            in enumerate(text_ids)
        }

        aligned_product_ids = []
        aligned_image_embeddings = []
        aligned_text_embeddings = []

        for image_index, product_id in enumerate(image_ids):

            if product_id not in text_index:
                continue

            text_index_position = (
                text_index[product_id]
            )

            aligned_product_ids.append(
                product_id
            )

            aligned_image_embeddings.append(
                image_embeddings[image_index]
            )

            aligned_text_embeddings.append(
                text_embeddings[text_index_position]
            )

        aligned_product_ids = np.array(
            aligned_product_ids
        )

        aligned_image_embeddings = np.array(
            aligned_image_embeddings
        )

        aligned_text_embeddings = np.array(
            aligned_text_embeddings
        )

        logger.info(
            f"Aligned {len(aligned_product_ids):,} products."
        )

        return (
            aligned_product_ids,
            aligned_image_embeddings,
            aligned_text_embeddings,
        )

    def normalize_embeddings(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Normalize image and text embeddings before fusion.
        """

        logger.info("Normalizing embeddings...")

        image_norm = np.linalg.norm(
            image_embeddings,
            axis=1,
            keepdims=True,
        )

        text_norm = np.linalg.norm(
            text_embeddings,
            axis=1,
            keepdims=True,
        )

        image_embeddings = (
            image_embeddings /
            np.maximum(image_norm, 1e-12)
        )

        text_embeddings = (
            text_embeddings /
            np.maximum(text_norm, 1e-12)
        )

        logger.info("Embedding normalization completed.")

        return (
            image_embeddings,
            text_embeddings,
        )

    def fuse_embeddings(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Combine image and text embeddings using concatenation.
        """

        logger.info(
            "Fusing image and text embeddings..."
        )

        fused_embeddings = np.concatenate(
            [
                image_embeddings,
                text_embeddings,
            ],
            axis=1,
        )

        logger.info(
            f"Fused embedding shape: "
            f"{fused_embeddings.shape}"
        )

        return fused_embeddings

    def save_fused_embeddings(
        self,
        product_ids: np.ndarray,
        fused_embeddings: np.ndarray,
    ) -> Path:
        """
        Save product IDs and fused multimodal embeddings.
        """

        output_dir = config.paths.embeddings

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir /
            "multimodal_embeddings.npz"
        )

        np.savez_compressed(
            output_path,
            product_ids=product_ids,
            embeddings=fused_embeddings,
        )

        logger.info(
            f"Multimodal embeddings saved to:\n"
            f"{output_path}"
        )

        return output_path

    def run(self) -> Path:
        """
        Execute the complete feature fusion pipeline.
        """

        logger.info("=" * 60)
        logger.info(
            "Starting multimodal feature fusion..."
        )
        logger.info("=" * 60)

        (
            image_product_ids,
            image_embeddings,
            text_product_ids,
            text_embeddings,
        ) = self.load_embeddings()

        if image_embeddings.shape[1] != (
            self.image_embedding_size
        ):

            raise ValueError(
                "Unexpected image embedding dimension. "
                f"Expected {self.image_embedding_size}, "
                f"but received {image_embeddings.shape[1]}."
            )

        if text_embeddings.shape[1] != (
            self.text_embedding_size
        ):

            raise ValueError(
                "Unexpected text embedding dimension. "
                f"Expected {self.text_embedding_size}, "
                f"but received {text_embeddings.shape[1]}."
            )

        (
            product_ids,
            aligned_image_embeddings,
            aligned_text_embeddings,
        ) = self.align_embeddings(
            image_product_ids,
            image_embeddings,
            text_product_ids,
            text_embeddings,
        )

        if len(product_ids) == 0:

            raise ValueError(
                "No products have both image and text embeddings."
            )

        if config.metadata.normalize_embeddings:

            (
                aligned_image_embeddings,
                aligned_text_embeddings,
            ) = self.normalize_embeddings(
                aligned_image_embeddings,
                aligned_text_embeddings,
            )

        fused_embeddings = self.fuse_embeddings(
            aligned_image_embeddings,
            aligned_text_embeddings,
        )

        output_path = self.save_fused_embeddings(
            product_ids,
            fused_embeddings,
        )

        logger.info("=" * 60)
        logger.info(
            "Multimodal feature fusion completed."
        )
        logger.info("=" * 60)

        return output_path


if __name__ == "__main__":

    fusion = FeatureFusion()

    fusion.run()

"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : image_encoder.py

Purpose
-------
Convert product images into numerical image embeddings using a pretrained
ResNet50 model.

Why this file exists
--------------------
Machine learning models cannot directly understand image files like .jpg or .png.
They need numbers. This file loads every product image, passes it through a
pretrained image model, and saves one numeric vector per product image.

The saved embeddings can later be combined with text metadata and demand data.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# This module uses PyTorch and torchvision. PyTorch handles tensors and model
# execution. torchvision gives us pretrained computer-vision models like ResNet50.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import config
from src.utils.logger import logger


class ProductImageDataset(Dataset):
    """
    PyTorch Dataset for product images.

    A Dataset is a small wrapper around our image files. It tells PyTorch:

    1. How many images exist.
    2. How to load one image when given its index.

    DataLoader will use this class later to load images in batches.
    """

    def __init__(
        self,
        image_paths: list[Path],
        transform: transforms.Compose,
    ) -> None:
        """
        Store image paths and image transformations.

        Parameters
        ----------
        image_paths : list[Path]
            Full paths of product image files.

        transform : transforms.Compose
            Preprocessing steps applied before sending images to ResNet50.
        """

        # Store all image paths so __getitem__ can load them one by one.
        self.image_paths = image_paths

        # Transform converts PIL images into normalized PyTorch tensors.
        self.transform = transform

    def __len__(self) -> int:
        """
        Return the number of images in this dataset.

        PyTorch DataLoader calls this method to know how many items it can load.
        """

        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor]:
        """
        Load and transform one image.

        Parameters
        ----------
        index : int
            Position of the image inside self.image_paths.

        Returns
        -------
        tuple[str, torch.Tensor]
            Product ID and transformed image tensor.
        """

        image_path = self.image_paths[index]

        # The product ID is taken from the filename.
        # Example: data/raw/images/15970.jpg -> product_id = "15970".
        product_id = image_path.stem

        # Open the image and force RGB mode.
        # This avoids issues if an image is grayscale or has an alpha channel.
        image = Image.open(image_path).convert("RGB")

        # Apply resizing, tensor conversion, and normalization.
        image_tensor = self.transform(image)

        return product_id, image_tensor


class ImageEncoder:
    """
    Extract image embeddings from product images using ResNet50.

    ResNet50 is originally trained to classify ImageNet images. Here, we remove
    the final classification layer and use the internal 2048-number feature
    vector as the image embedding.
    """

    def __init__(self) -> None:
        """
        Prepare paths, device, transforms, and pretrained model.
        """

        # Image folder expected after downloading the Kaggle dataset.
        self.image_folder = (
            config.paths.raw_data /
            config.dataset.image_folder
        )

        # Use the filtered metadata created by prepare_metadata.py.
        # Only products kept after the articleType frequency filter
        # should be encoded for the fusion / recovery experiment.
        self.metadata_path = (
            config.paths.processed_data /
            config.dataset.metadata_file
        )

        # Use GPU if available; otherwise use CPU.
        # On most laptops this will be CPU unless CUDA is installed.
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info("Using device: %s", self.device)

        # Preprocessing must match what ResNet50 expects.
        # Resize -> convert to tensor -> normalize with ImageNet statistics.
        self.transform = transforms.Compose(
            [
                transforms.Resize(config.dataset.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        # Load pretrained ResNet50 and prepare it for feature extraction.
        self.model = self._load_model()

    def _load_model(self) -> nn.Module:
        """
        Load pretrained ResNet50 and remove its final classification layer.

        Returns
        -------
        nn.Module
            ResNet50 model that outputs image embeddings instead of class scores.
        """

        logger.info("Loading pretrained ResNet50 model...")

        # Newer torchvision versions use weights=..., older versions used
        # pretrained=True. This code uses the modern API.
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)

        # The original final layer predicts 1000 ImageNet classes.
        # nn.Identity() replaces that final layer with "do nothing", so the
        # model returns the 2048-dimensional feature vector before classification.
        model.fc = nn.Identity()

        # Move the model to CPU/GPU and set evaluation mode.
        # eval() turns off training-specific behavior such as dropout.
        model = model.to(self.device)
        model.eval()

        logger.info("ResNet50 model loaded successfully.")

        return model

    # ==================================================================
    # Collect Image Paths
    # ==================================================================

    def get_filtered_product_ids(self) -> set[str]:
        """
        Load product IDs from the filtered metadata file.

        Returns
        -------
        set[str]
            Product IDs retained after the articleType frequency filter.
        """

        logger.info("Loading filtered product IDs...")

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Filtered metadata file not found:\n{self.metadata_path}\n"
                "Run prepare_metadata.py before image encoding."
            )

        metadata = pd.read_csv(
            self.metadata_path,
            low_memory=False,
        )

        if "id" not in metadata.columns:
            raise ValueError(
                f"Required column 'id' is missing from "
                f"{self.metadata_path.name}."
            )

        product_ids = (
            metadata["id"]
            .dropna()
            .astype(str)
        )

        logger.info(
            "Filtered metadata contains %d products.",
            len(product_ids),
        )

        return set(product_ids)

    def get_image_paths(self) -> list[Path]:
        """
        Collect image files for products in the filtered metadata.

        Images still live in data/raw/images/. Only files whose product ID
        appears in filtered_styles.csv are kept.

        Returns
        -------
        list[Path]
            List of paths pointing to product images.
        """

        logger.info("Collecting image paths...")

        if not self.image_folder.exists():
            raise FileNotFoundError(
                f"Image folder not found:\n{self.image_folder}"
            )

        filtered_product_ids = self.get_filtered_product_ids()

        image_paths: list[Path] = []
        missing_images = 0

        # Look up each retained product ID in the raw image folder.
        for product_id in sorted(filtered_product_ids):

            image_found = False

            for extension in config.dataset.valid_extensions:

                image_path = self.image_folder / f"{product_id}{extension}"

                if image_path.exists():
                    image_paths.append(image_path)
                    image_found = True
                    break

            if not image_found:
                missing_images += 1

        # Sort the paths so the processing order is consistent across runs.
        image_paths.sort()

        logger.info(
            "Found %d images matching filtered metadata.",
            len(image_paths),
        )

        if missing_images > 0:
            logger.warning(
                "%d filtered products do not have matching images.",
                missing_images,
            )

        return image_paths

    # ==================================================================
    # Extract Embeddings
    # ==================================================================

    def extract_embeddings(
        self,
        image_paths: list[Path],
    ) -> tuple[list[str], np.ndarray]:
        """
        Extract ResNet50 embeddings from product images.

        Images are processed in batches rather than loading the entire dataset
        into memory at once.
        """

        logger.info("Starting image embedding extraction...")

        dataset = ProductImageDataset(
            image_paths=image_paths,
            transform=self.transform,
        )

        # Use the shared metadata-recovery batch size so image and text
        # encoders can be tuned from one place in config.py.
        dataloader = DataLoader(
            dataset,
            batch_size=config.metadata.batch_size,
            shuffle=False,
        )

        product_ids: list[str] = []
        embeddings: list[np.ndarray] = []

        # We are only extracting features, not training ResNet50.
        # torch.no_grad() reduces memory usage and makes inference faster.
        with torch.no_grad():

            for batch_number, (batch_ids, images) in enumerate(
                dataloader,
                start=1,
            ):

                # Move image tensors to the selected device.
                images = images.to(self.device)

                # Run the model and get one 2048-value embedding per image.
                batch_embeddings = self.model(images)

                # Convert from PyTorch tensor to NumPy array for easier saving.
                batch_embeddings_array = (
                    batch_embeddings
                    .cpu()
                    .numpy()
                )

                # Keep product IDs in the same order as the embeddings.
                product_ids.extend(batch_ids)
                embeddings.append(batch_embeddings_array)

                # Log progress so long runs do not look stuck.
                if (
                    batch_number % 50 == 0
                    or batch_number == len(dataloader)
                ):
                    logger.info(
                        "Processed batch %d/%d",
                        batch_number,
                        len(dataloader),
                    )

        if not embeddings:
            raise ValueError("No embeddings were created.")

        # Stack all batch arrays into one final 2D array.
        # Shape will be: number_of_images x 2048.
        image_embeddings = np.vstack(embeddings)

        logger.info("Image embedding extraction completed.")
        logger.info("Embedding shape: %s", image_embeddings.shape)

        return product_ids, image_embeddings

    # ==================================================================
    # Save Embeddings
    # ==================================================================

    def save_embeddings(
        self,
        product_ids: list[str],
        embeddings: np.ndarray,
    ) -> Path:
        """
        Save image embeddings to disk.

        Returns
        -------
        Path
            Location of the saved embedding file.
        """

        output_dir = config.paths.embeddings

        # Create data/embeddings if it does not already exist.
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = output_dir / "image_embeddings.npz"

        # .npz is a compressed NumPy file. It can store multiple arrays together.
        # We save product_ids and embeddings together so their relationship is not
        # lost later in the pipeline.
        np.savez_compressed(
            output_path,
            product_ids=np.array(product_ids),
            embeddings=embeddings,
        )

        logger.info("Image embeddings saved to:\n%s", output_path)

        return output_path

    # ==================================================================
    # Run Complete Pipeline
    # ==================================================================

    def run(self) -> Path:
        """
        Execute the complete image embedding pipeline.

        Returns
        -------
        Path
            Path of the saved embedding file.
        """

        logger.info("=" * 60)
        logger.info("Starting image embedding pipeline...")
        logger.info("=" * 60)

        # Step 1: Find all product image paths.
        image_paths = self.get_image_paths()

        if not image_paths:
            raise FileNotFoundError("No supported images were found.")

        # Step 2: Convert images into ResNet50 embeddings.
        product_ids, embeddings = self.extract_embeddings(image_paths)

        # Step 3: Save embeddings to data/embeddings/image_embeddings.npz.
        output_path = self.save_embeddings(
            product_ids,
            embeddings,
        )

        logger.info("=" * 60)
        logger.info("Image embedding pipeline completed.")
        logger.info("=" * 60)

        return output_path


# ======================================================================
# Entry Point
# ======================================================================

if __name__ == "__main__":

    encoder = ImageEncoder()

    encoder.run()


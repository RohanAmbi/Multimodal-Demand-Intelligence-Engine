"""
Prepare metadata for the articleType recovery experiment.

Purpose
-------
Read the original styles.csv and retain only articleType classes
with at least the minimum number of products defined in config.py.

The original styles.csv is never modified.

Output
------
filtered_styles.csv
"""

from pathlib import Path

import pandas as pd

from config import config


def prepare_metadata() -> Path:
    """
    Filter styles.csv using the minimum articleType frequency
    configured in config.py.

    Returns
    -------
    Path
        Path to the filtered metadata file.
    """

    # ------------------------------------------------------------------
    # Input and output paths
    # ------------------------------------------------------------------

    input_path = (
        config.paths.raw_data
        / config.dataset.raw_metadata_file
    )

    output_path = (
        config.paths.processed_data
        / config.dataset.metadata_file
    )

    # Make sure the processed directory exists.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Check input file
    # ------------------------------------------------------------------

    if not input_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{input_path}"
        )

    print("=" * 60)
    print("METADATA PREPARATION")
    print("=" * 60)

    print(f"Input file : {input_path}")
    print(f"Output file: {output_path}")

    # ------------------------------------------------------------------
    # Load styles.csv
    # ------------------------------------------------------------------

    df = pd.read_csv(
        input_path,
        low_memory=False,
        on_bad_lines="skip",
    )

    print(f"\nOriginal products : {len(df):,}")
    print(
        f"Original articleTypes : "
        f"{df['articleType'].nunique():,}"
    )

    # ------------------------------------------------------------------
    # Count articleType frequency
    # ------------------------------------------------------------------

    article_type_counts = (
        df["articleType"]
        .value_counts()
    )

    minimum_frequency = (
        config.dataset.minimum_article_type_frequency
    )

    # Keep articleTypes that meet the threshold.
    valid_article_types = (
        article_type_counts[
            article_type_counts >= minimum_frequency
        ]
        .index
    )

    # ------------------------------------------------------------------
    # Filter dataset
    # ------------------------------------------------------------------

    filtered_df = df[
        df["articleType"].isin(
            valid_article_types
        )
    ].copy()

    # A few raw styles.csv rows have no season. Use Summer so later
    # simulation never writes a blank catalog_season.
    filtered_df["season"] = (
        filtered_df["season"]
        .fillna("Summer")
    )

    # ------------------------------------------------------------------
    # Save filtered dataset
    # ------------------------------------------------------------------

    filtered_df.to_csv(
        output_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    print(
        f"\nMinimum articleType frequency: "
        f"{minimum_frequency}"
    )

    print(
        f"Retained articleTypes : "
        f"{filtered_df['articleType'].nunique():,}"
    )

    print(
        f"Retained products     : "
        f"{len(filtered_df):,}"
    )

    print(
        f"Removed products      : "
        f"{len(df) - len(filtered_df):,}"
    )

    print("\nArticleType distribution:")

    print(
        filtered_df["articleType"]
        .value_counts()
        .to_string()
    )

    print("\nMetadata preparation completed.")
    print("=" * 60)

    return output_path


if __name__ == "__main__":
    prepare_metadata()
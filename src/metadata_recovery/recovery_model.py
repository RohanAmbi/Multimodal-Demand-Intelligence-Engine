"""
Project : Multimodal Retail Demand Intelligence Platform
File    : recovery_model.py

Purpose
-------
Prepare the dataset for articleType recovery using the fused
image + text embeddings.

Part 1:
    1. Load multimodal embeddings.
    2. Load filtered_styles.csv.
    3. Match embeddings with metadata using product ID.
    4. Hold out 100 products as the final masked set.
    5. Keep their original articleType as ground truth.
    6. Create the remaining labelled development dataset.

Part 2:
    1. Load the development embeddings and metadata.
    2. Encode articleType into numbers for XGBoost.
    3. Hold out a stratified 15% locked test set.
    4. Use the remaining 85% for a faster search:
       stratified 12,000-row subsample + 6 configs + Stratified 3-Fold CV.
    5. Refit the winning parameters on ALL 85%.
    6. Evaluate once on the locked test set.
    7. Save the trained model, label mapping, and metrics.

Part 3:
    1. Load the locked XGBoost model and label encoder from Part 2.
    2. Load the 100 masked embeddings (features only).
    3. Predict articleType for those 100 products.
    4. Compare predictions to masked_ground_truth.csv.
    5. Save recovered labels and recovery metrics.

The 100 masked products are NOT used in Part 2.

Beginner overview
-----------------
Think of three piles of products:

    34,714 usable products (fused embedding + articleType)
            |
    randomly pick 100 (stratified by articleType)
            |                             MASKED SET
            |                             (untouched until Part 3)
            v
    remaining ~34,614  ---------------->  DEVELOPMENT SET
                                          15% locked test
                                          85% train/tune (3-fold CV on 12k subsample,
                                              then full 85% refit)

The 100 masked products still have embeddings. We only "hide" articleType
from the model. We save the true articleType in a private CSV so we can
score recovery later.
"""

from __future__ import annotations

# Beginner note:
# This lets us write modern type hints such as tuple[np.ndarray, np.ndarray].

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
from config import config
from src.utils.logger import logger
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)




class ArticleTypeRecovery:
    """
    ArticleType recovery experiment.

    Part 1: hold out 100 masked products and save the development set.
    Part 2: 15% locked test; search on a 12k subsample with 3-fold CV;
    refit the winner on all 85%.
    Part 3: predict articleType for the 100 masked products.

    Beginner note:
    A class groups related settings and functions.
    __init__ only stores paths/settings.
    run() currently starts Part 1. __main__ calls run_model_development()
    so executing the file starts Part 2. run_masked_recovery() is Part 3.
    """

    def __init__(self) -> None:

        logger.info("Initializing ArticleType recovery pipeline...")

        # --------------------------------------------------------------
        # Input files
        # --------------------------------------------------------------
        # These files were created earlier:
        # - multimodal_embeddings.npz  <- feature_fusion.py
        # - filtered_styles.csv        <- prepare_metadata.py

        self.embedding_path = (
            config.paths.embeddings
            / "multimodal_embeddings.npz"
        )

        self.metadata_path = (
            config.paths.processed_data
            / config.dataset.metadata_file
        )

        # --------------------------------------------------------------
        # Experiment settings
        # --------------------------------------------------------------
        # 100 = the "genuinely missing articleType" demo set.
        # random_state comes from config.py so the experiment is reproducible
        # from one place. The same seed selects the same 100 products every run.

        self.masked_sample_size = 100

        self.random_state = config.metadata.random_state

        # --------------------------------------------------------------
        # Output directory
        # --------------------------------------------------------------
        # All Part 1 outputs go under data/processed/recovery/

        self.output_dir = (
            config.paths.processed_data
            / "recovery"
        )

        # mkdir(..., exist_ok=True): create folder if missing; ignore if it exists.
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ------------------------------------------------------------------
    # Load fused embeddings
    # ------------------------------------------------------------------

    def load_embeddings(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Load product IDs and fused vectors from multimodal_embeddings.npz.

        Returns
        -------
        product_ids : 1D array of strings
        embeddings  : 2D array, shape (N, 2432)

        Beginner note:
        .npz is a compressed NumPy archive with named arrays, like a zip of tables.
        We expect keys: "product_ids" and "embeddings".
        """

        logger.info("Loading multimodal embeddings...")

        if not self.embedding_path.exists():

            raise FileNotFoundError(
                f"Multimodal embeddings not found:\n"
                f"{self.embedding_path}"
            )

        # allow_pickle=True is needed because product_ids were saved as text.
        data = np.load(
            self.embedding_path,
            allow_pickle=True,
        )

        # astype(str) makes IDs comparable with the CSV "id" column.
        product_ids = (
            data["product_ids"]
            .astype(str)
        )

        embeddings = data["embeddings"]

        logger.info(
            f"Loaded {len(product_ids):,} "
            f"multimodal embeddings."
        )

        logger.info(
            f"Embedding shape: {embeddings.shape}"
        )

        return product_ids, embeddings

    # ------------------------------------------------------------------
    # Load filtered metadata
    # ------------------------------------------------------------------

    def load_metadata(self) -> pd.DataFrame:
        """
        Load filtered_styles.csv (products that passed the articleType frequency filter).

        Beginner note:
        A DataFrame is a table. We mainly need:
        - id           -> match to embeddings
        - articleType  -> the label we will recover later
        """

        logger.info("Loading filtered metadata...")

        if not self.metadata_path.exists():

            raise FileNotFoundError(
                f"Filtered metadata not found:\n"
                f"{self.metadata_path}"
            )

        df = pd.read_csv(
            self.metadata_path,
            low_memory=False,
        )

        required_columns = {
            "id",
            "articleType",
        }

        # Set subtraction: required names that are not in the CSV.
        missing_columns = (
            required_columns
            - set(df.columns)
        )

        if missing_columns:

            raise ValueError(
                "Required columns missing from "
                f"filtered_styles.csv: {missing_columns}"
            )

        df["id"] = (
            df["id"]
            .astype(str)
        )

        logger.info(
            f"Loaded {len(df):,} metadata rows."
        )

        return df

    # ------------------------------------------------------------------
    # Match embeddings with metadata
    # ------------------------------------------------------------------

    def create_aligned_dataset(
        self,
        product_ids: np.ndarray,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Keep only products that have BOTH a fused embedding AND metadata.

        After this function, row i means the same product in:
        - aligned_product_ids[i]
        - aligned_embeddings[i]
        - aligned_metadata.iloc[i]

        Beginner note:
        Alignment = same product, same row position. Without this, we might
        train on product A's vector with product B's articleType.
        """

        logger.info(
            "Matching multimodal embeddings with metadata..."
        )

        # Create a lookup table containing only the information
        # required for the recovery experiment.
        #
        # .drop_duplicates(subset="id") keeps one row per product.
        # .set_index("id") lets us fetch a row with lookup.loc["15970"].
        metadata_lookup = (
            metadata[
                [
                    "id",
                    "articleType",
                ]
            ]
            .drop_duplicates(
                subset="id"
            )
            .set_index("id")
        )

        # Keep only products that exist in both datasets.
        # Walk embeddings first so the order stays the fused-file order.
        common_ids = [
            product_id
            for product_id in product_ids
            if product_id in metadata_lookup.index
        ]

        if not common_ids:

            raise ValueError(
                "No matching product IDs were found "
                "between embeddings and metadata."
            )

        # Find the corresponding embedding positions.
        # Example: {"15970": 0, "39386": 1, ...}
        embedding_index = {
            product_id: index
            for index, product_id
            in enumerate(product_ids)
        }

        # Stack the embedding rows in the same order as common_ids.
        aligned_embeddings = np.array(
            [
                embeddings[
                    embedding_index[product_id]
                ]
                for product_id in common_ids
            ]
        )

        # .loc[common_ids] pulls metadata rows in that same order.
        # .reset_index() turns the id index back into a normal column.
        aligned_metadata = (
            metadata_lookup
            .loc[common_ids]
            .reset_index()
        )

        aligned_product_ids = np.array(
            common_ids
        )

        logger.info(
            f"Aligned products: "
            f"{len(aligned_product_ids):,}"
        )

        return (
            aligned_product_ids,
            aligned_embeddings,
            aligned_metadata,
        )

    # ------------------------------------------------------------------
    # Create masked and development datasets
    # ------------------------------------------------------------------

    def create_masked_dataset(
        self,
        product_ids: np.ndarray,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
    ) -> None:
        """
        Split aligned products into:
        - 100 masked products (final recovery demo; excluded from train/test)
        - remaining development products (Part 2 train/test pool)

        The 100 products are sampled with stratification on articleType
        so the masked set still covers all clothing types.

        Beginner note:
        We do this split FIRST, before any train/test split. That is the
        no-leakage rule: the 100 products must never enter model development.
        """

        logger.info(
            f"Creating final masked set of "
            f"{self.masked_sample_size} products..."
        )

        total_products = len(product_ids)

        if total_products <= self.masked_sample_size:

            raise ValueError(
                "Not enough products to create "
                "the masked dataset."
            )

        # --------------------------------------------------------------
        # Select 100 products, stratified by articleType
        # --------------------------------------------------------------
        # Why stratify?
        # A plain random sample of 100 could by chance take too many Tshirts
        # and almost no Flats. Then the final recovery demo would not
        # represent every class.
        #
        # stratify=articleType asks sklearn to keep roughly the same class
        # mix in the 100 masked products as in the full aligned set.
        #
        # train_test_split is reused here as a "hold out 100 rows" tool:
        #   development_indices = the large remainder (~34,614)
        #   masked_indices      = the 100 held-out products
        #
        # random_state comes from config.metadata.random_state (42).

        all_indices = np.arange(total_products)

        development_indices, masked_indices = train_test_split(
            all_indices,
            test_size=self.masked_sample_size,
            random_state=self.random_state,
            stratify=metadata["articleType"],
        )

        # Sort only for nicer saved files; it does not change which products
        # were selected.
        masked_indices = np.sort(masked_indices)
        development_indices = np.sort(development_indices)

        # --------------------------------------------------------------
        # Masked dataset
        # --------------------------------------------------------------
        # Square brackets with a list of row numbers means:
        # "give me those rows only".

        masked_product_ids = (
            product_ids[masked_indices]
        )

        masked_embeddings = (
            embeddings[masked_indices]
        )

        # .iloc[...] selects pandas rows by position (0, 1, 2, ...).
        # .copy() makes an independent table so later edits are safe.
        masked_metadata = (
            metadata
            .iloc[masked_indices]
            .copy()
        )

        # Keep articleType separately as ground truth.
        # This is the "private copy". Part 3 will predict articleType
        # from embeddings, then we compare against this file.
        masked_ground_truth = (
            masked_metadata[
                [
                    "id",
                    "articleType",
                ]
            ]
            .copy()
        )

        # --------------------------------------------------------------
        # Development dataset
        # --------------------------------------------------------------
        # These products still have articleType visible. Part 2 will
        # split THEM into train (70%), validation (15%), and test (15%).

        development_product_ids = (
            product_ids[development_indices]
        )

        development_embeddings = (
            embeddings[development_indices]
        )

        development_metadata = (
            metadata
            .iloc[development_indices]
            .copy()
        )

        # --------------------------------------------------------------
        # Save development embeddings
        # --------------------------------------------------------------
        # Train/validation/test in Part 2 will load this .npz.

        development_embedding_path = (
            self.output_dir
            / "development_embeddings.npz"
        )

        np.savez_compressed(
            development_embedding_path,
            product_ids=development_product_ids,
            embeddings=development_embeddings,
        )

        # --------------------------------------------------------------
        # Save development metadata
        # --------------------------------------------------------------
        # Contains id + articleType for the ~34,614 labelled products.

        development_metadata_path = (
            self.output_dir
            / "development_metadata.csv"
        )

        development_metadata.to_csv(
            development_metadata_path,
            index=False,
        )

        # --------------------------------------------------------------
        # Save masked embeddings
        # --------------------------------------------------------------
        # Used later as X (input) when we recover the 100 missing labels.
        # articleType is NOT stored here on purpose.

        masked_embedding_path = (
            self.output_dir
            / "masked_embeddings.npz"
        )

        np.savez_compressed(
            masked_embedding_path,
            product_ids=masked_product_ids,
            embeddings=masked_embeddings,
        )

        # --------------------------------------------------------------
        # Save masked ground truth
        # --------------------------------------------------------------
        # Private labels for the final demo. Do not use this file as
        # training input.

        masked_ground_truth_path = (
            self.output_dir
            / "masked_ground_truth.csv"
        )

        masked_ground_truth.to_csv(
            masked_ground_truth_path,
            index=False,
        )

        # --------------------------------------------------------------
        # Logging
        # --------------------------------------------------------------

        logger.info(
            f"Development products: "
            f"{len(development_product_ids):,}"
        )

        logger.info(
            f"Masked products: "
            f"{len(masked_product_ids):,}"
        )

        logger.info(
            f"Development embeddings saved to:\n"
            f"{development_embedding_path}"
        )

        logger.info(
            f"Development metadata saved to:\n"
            f"{development_metadata_path}"
        )

        logger.info(
            f"Masked embeddings saved to:\n"
            f"{masked_embedding_path}"
        )

        logger.info(
            f"Masked ground truth saved to:\n"
            f"{masked_ground_truth_path}"
        )

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Execute Part 1 in order: load → align → hold out 100 → save files.

        Beginner note:
        This is the Part 1 manager. __main__ currently calls
        run_model_development() instead, so running the file starts Part 2.
        """

        logger.info("=" * 60)
        logger.info(
            "Starting ArticleType recovery preparation..."
        )
        logger.info("=" * 60)

        # Load inputs.
        product_ids, embeddings = (
            self.load_embeddings()
        )

        metadata = (
            self.load_metadata()
        )

        # Align embeddings and metadata.
        (
            product_ids,
            embeddings,
            metadata,
        ) = self.create_aligned_dataset(
            product_ids,
            embeddings,
            metadata,
        )

        # Validate alignment.
        # All three must have the same number of rows, otherwise a later
        # iloc[...] would mix the wrong product with the wrong label.
        if not (
            len(product_ids)
            == len(embeddings)
            == len(metadata)
        ):

            raise ValueError(
                "Product IDs, embeddings, and metadata "
                "are not aligned."
            )

        # Create final masked set and development set.
        self.create_masked_dataset(
            product_ids,
            embeddings,
            metadata,
        )

        logger.info("=" * 60)
        logger.info(
            "ArticleType recovery preparation completed."
        )
        logger.info("=" * 60)



    # ------------------------------------------------------------------
    # Load development data
    # ------------------------------------------------------------------

    def load_development_data(
        self,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """
        Load the ~34,614 labelled products saved by Part 1.

        The 100 masked products are NOT loaded here.

        Returns
        -------
        embeddings : 2D array, shape (N, 2432)
            Fused image + text vectors. This is X (features).
        metadata : DataFrame
            Table with id and articleType. articleType is y (target).

        Beginner note:
        Part 2 must start from these files, not from the original fused
        .npz, because that fused file still contains the 100 holdouts.
        """

        logger.info(
            "Loading development dataset..."
        )

        development_embedding_path = (
            self.output_dir
            / "development_embeddings.npz"
        )

        development_metadata_path = (
            self.output_dir
            / "development_metadata.csv"
        )

        # --------------------------------------------------------------
        # Check that both files exist
        # --------------------------------------------------------------

        if not development_embedding_path.exists():

            raise FileNotFoundError(
                "Development embeddings not found:\n"
                f"{development_embedding_path}"
            )

        if not development_metadata_path.exists():

            raise FileNotFoundError(
                "Development metadata not found:\n"
                f"{development_metadata_path}"
            )

        # --------------------------------------------------------------
        # Load fused embeddings
        # --------------------------------------------------------------

        # allow_pickle=True is needed because product_ids were saved as text.
        embedding_data = np.load(
            development_embedding_path,
            allow_pickle=True,
        )

        product_ids = (
            embedding_data["product_ids"]
            .astype(str)
        )

        embeddings = (
            embedding_data["embeddings"]
        )

        # --------------------------------------------------------------
        # Load articleType metadata
        # --------------------------------------------------------------

        metadata = pd.read_csv(
            development_metadata_path,
            low_memory=False,
        )

        metadata["id"] = (
            metadata["id"]
            .astype(str)
        )

        # --------------------------------------------------------------
        # Verify alignment
        # --------------------------------------------------------------
        #
        # array_equal is True only if every ID is in the SAME ORDER
        # in both files. Row 0 of X must belong to row 0 of y.
        # Otherwise we would train on product A's vector with B's label.
        #

        metadata_ids = (
            metadata["id"]
            .to_numpy()
        )

        if not np.array_equal(
            product_ids,
            metadata_ids,
        ):

            raise ValueError(
                "Development embeddings and metadata "
                "are not aligned by product ID."
            )

        # .isna().any() is True if even one articleType is blank.
        # Stratified split and XGBoost cannot use a missing label.
        if metadata["articleType"].isna().any():

            raise ValueError(
                "Missing articleType values found "
                "inside the development dataset."
            )

        logger.info(
            f"Development products : "
            f"{len(metadata):,}"
        )

        logger.info(
            f"Feature dimensions   : "
            f"{embeddings.shape[1]:,}"
        )

        logger.info(
            f"ArticleType classes  : "
            f"{metadata['articleType'].nunique():,}"
        )

        return embeddings, metadata

    # ------------------------------------------------------------------
    # Prepare target labels
    # ------------------------------------------------------------------

    def prepare_target(
        self,
        metadata: pd.DataFrame,
    ) -> tuple[np.ndarray, LabelEncoder]:
        """
        Convert articleType names into numerical labels.

        Example
        -------
        Casual Shoes -> 0
        Shirts       -> 1
        Tshirts      -> 2

        Beginner note:
        XGBoost does not train on the words "Tshirts" / "Shirts".
        LabelEncoder learns a fixed mapping and stores it so Part 3
        can turn a predicted 2 back into "Tshirts".
        """

        logger.info(
            "Encoding articleType labels..."
        )

        label_encoder = LabelEncoder()

        article_types = (
            metadata["articleType"]
            .astype(str)
            .to_numpy()
        )

        y = label_encoder.fit_transform(
            article_types
        )

        logger.info(
            f"Encoded "
            f"{len(label_encoder.classes_):,} "
            "articleType classes."
        )

        return y, label_encoder

    # ------------------------------------------------------------------
    # Create locked test set
    # ------------------------------------------------------------------

    def create_locked_test_split(
        self,
        embeddings: np.ndarray,
        y: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Separate 15% of the development data as a locked test set.

        The locked test set is NOT used during hyperparameter tuning.

        The remaining 85% is used for:
        - a faster search (subsample + 3-fold CV)
        - then one final refit on ALL 85%

        Beginner note:
        "Locked" means we look at these labels only once, at the end.
        If we tuned on them, the test score would look better than it
        would on truly new products.
        """

        logger.info(
            "Creating stratified 85% training/tuning "
            "and 15% locked test split..."
        )

        (
            X_train_tune,
            X_test,
            y_train_tune,
            y_test,
        ) = train_test_split(
            embeddings,
            y,

            # 15% stays completely outside hyperparameter tuning.
            test_size=0.15,

            # Makes the split reproducible.
            random_state=self.random_state,

            # Keeps approximately the same articleType proportions
            # in both groups.
            stratify=y,
        )

        logger.info(
            f"Training/tuning products : "
            f"{len(X_train_tune):,}"
        )

        logger.info(
            f"Locked test products     : "
            f"{len(X_test):,}"
        )

        return (
            X_train_tune,
            X_test,
            y_train_tune,
            y_test,
        )

    # ------------------------------------------------------------------
    # Build XGBoost model
    # ------------------------------------------------------------------

    def create_xgboost_model(
        self,
    ) -> XGBClassifier:
        """
        Create the base XGBoost multiclass classifier.

        RandomizedSearchCV will later overwrite n_estimators, max_depth,
        learning_rate, etc. This object is only the starting template.

        Beginner note:
        objective="multi:softprob" = predict a probability for every
        articleType, then pick the class with the highest probability.
        tree_method="hist" = a faster way to build trees on large tables.
        """

        logger.info(
            "Creating base XGBoost classifier..."
        )

        model = XGBClassifier(

            # Multiclass classification.
            objective="multi:softprob",

            # Efficient tree-building method.
            tree_method="hist",

            # Log loss is suitable for multiclass probabilities.
            eval_metric="mlogloss",

            # Use 2 CPU threads inside ONE XGBoost fit.
            #
            # Why not n_jobs=-1 on an i3 + 8 GB laptop?
            # Using every thread can freeze Windows, fill RAM, and
            # thermally throttle so the fit gets slower.
            #
            # RandomizedSearchCV stays at n_jobs=1, so only one model
            # runs at a time. n_jobs=2 is a safe start; try 4 later
            # if the laptop stays responsive.
            n_jobs=2,

            random_state=self.random_state,
        )

        return model

    # ------------------------------------------------------------------
    # Hyperparameter search
    # ------------------------------------------------------------------

    def tune_xgboost(
        self,
        model: XGBClassifier,
        X_train_tune: np.ndarray,
        y_train_tune: np.ndarray,
    ) -> RandomizedSearchCV:
        """
        Find a good XGBoost configuration using a faster search:

            stratified subsample (~12,000 rows)
                    +
            RandomizedSearchCV (6 random configs)
                    +
            Stratified 3-Fold CV
                    +
            Macro F1 scoring

        The winner is NOT the final model yet. run_model_development()
        refits those best parameters on ALL 85% training/tuning data.

        Beginner note:
        Cross-validation: split the search data into 3 folds. Train on 2,
        score on 1, rotate. Average the 3 scores. That estimate is more
        stable than a single train/val cut.

        RandomizedSearchCV: do not try every combo in the grid. Randomly
        pick 6 combos. 6 x 3 folds = 18 fits instead of 10 x 5 = 50.
        """

        logger.info(
            "Starting XGBoost hyperparameter search..."
        )

        # --------------------------------------------------------------
        # Hyperparameter search space
        # --------------------------------------------------------------
        #
        # RandomizedSearchCV does NOT test every possible combination.
        # It randomly selects a limited number of combinations from
        # these candidate values.
        #

        parameter_distributions = {

            # Number of boosting trees.
            "n_estimators": [
                150,
                200,
                300,
            ],

            # Maximum depth of each tree.
            #
            # Higher values allow more complex relationships but can
            # also overfit.
            "max_depth": [
                4,
                5,
                6,
                7,
            ],

            # How strongly each new tree contributes.
            #
            # Smaller values usually learn more gradually.
            "learning_rate": [
                0.03,
                0.05,
                0.08,
                0.10,
            ],

            # Percentage of training observations used by each tree.
            "subsample": [
                0.70,
                0.80,
                0.90,
                1.00,
            ],

            # Percentage of features available to each tree.
            "colsample_bytree": [
                0.60,
                0.70,
                0.80,
                0.90,
            ],

            # Minimum amount of information required before XGBoost
            # creates another split.
            "min_child_weight": [
                1,
                3,
                5,
            ],
        }

        # --------------------------------------------------------------
        # Smaller search sample (speed)
        # --------------------------------------------------------------
        # Tuning does not need every row. A stratified 12,000-row sample
        # keeps all articleTypes in roughly the same mix, but each fit
        # is much faster. The FINAL model is still trained on all 85%.

        search_sample_size = 12000

        if len(y_train_tune) > search_sample_size:

            logger.info(
                "Using a stratified subsample of %d rows "
                "for hyperparameter search...",
                search_sample_size,
            )

            (
                X_search,
                _,
                y_search,
                _,
            ) = train_test_split(
                X_train_tune,
                y_train_tune,
                train_size=search_sample_size,
                random_state=self.random_state,
                stratify=y_train_tune,
            )

        else:

            X_search = X_train_tune
            y_search = y_train_tune

        # --------------------------------------------------------------
        # Stratified 3-Fold Cross-Validation
        # --------------------------------------------------------------
        # n_splits=3 means 3 rounds:
        #   round 1: train on folds 2+3, score on fold 1
        #   round 2: train on folds 1+3, score on fold 2
        #   round 3: train on folds 1+2, score on fold 3

        cross_validation = StratifiedKFold(

            n_splits=3,
            shuffle=True,
            random_state=self.random_state,
        )

        # --------------------------------------------------------------
        # Randomized Search
        # --------------------------------------------------------------

        randomized_search = RandomizedSearchCV(

            estimator=model,

            param_distributions=(
                parameter_distributions
            ),

            # 6 random configs x 3 folds = 18 model fits on the subsample.
            n_iter=6,

            # Macro F1 gives every articleType equal importance,
            # irrespective of how many products belong to that class.
            scoring="f1_macro",

            cv=cross_validation,

            # Do not refit on the 12k subsample. The full 85% refit
            # happens in run_model_development() after we know the winner.
            refit=False,

            # One search trial at a time. Each XGBoost fit uses n_jobs=2.
            n_jobs=1,

            verbose=2,

            random_state=self.random_state,

            # If one configuration fails, show the error immediately
            # instead of silently assigning it a bad score.
            error_score="raise",
        )

        randomized_search.fit(
            X_search,
            y_search,
        )

        logger.info(
            "Hyperparameter search completed."
        )

        logger.info(
            f"Best Cross-Validation Macro F1: "
            f"{randomized_search.best_score_:.4f}"
        )

        logger.info(
            f"Best parameters: "
            f"{randomized_search.best_params_}"
        )

        return randomized_search

    # ------------------------------------------------------------------
    # Evaluate final model
    # ------------------------------------------------------------------

    def evaluate_locked_test_set(
        self,
        model: XGBClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        label_encoder: LabelEncoder,
    ) -> dict:
        """
        Evaluate the final tuned model on the locked test set.

        This is the first time the model sees these products.

        Beginner note:
        Accuracy = overall fraction correct (easy to interpret, can hide
        rare classes).
        Macro F1 = average F1 across the 23 articleTypes (rare classes
        count equally). This is our main "is every type recovered?" score.
        Weighted F1 = F1 weighted by class size (common types matter more).
        Confusion matrix: rows = true type, columns = predicted type.
        Large numbers on the diagonal are good.
        """

        logger.info("=" * 60)
        logger.info(
            "Evaluating final model on locked test set..."
        )
        logger.info("=" * 60)

        predictions = model.predict(
            X_test
        )

        # --------------------------------------------------------------
        # Overall accuracy
        # --------------------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        # --------------------------------------------------------------
        # Macro metrics
        # --------------------------------------------------------------
        #
        # Every articleType gets equal importance.
        #

        macro_precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        macro_recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        # --------------------------------------------------------------
        # Weighted metrics
        # --------------------------------------------------------------
        #
        # ArticleTypes with more observations contribute more heavily.
        #

        weighted_precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        weighted_recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        # --------------------------------------------------------------
        # Classification report
        # --------------------------------------------------------------

        report = classification_report(
            y_test,
            predictions,
            target_names=label_encoder.classes_,
            zero_division=0,
        )

        # --------------------------------------------------------------
        # Confusion matrix
        # --------------------------------------------------------------

        matrix = confusion_matrix(
            y_test,
            predictions,
        )

        logger.info(
            f"Test Accuracy            : "
            f"{accuracy:.4f}"
        )

        logger.info(
            f"Test Macro Precision     : "
            f"{macro_precision:.4f}"
        )

        logger.info(
            f"Test Macro Recall        : "
            f"{macro_recall:.4f}"
        )

        logger.info(
            f"Test Macro F1            : "
            f"{macro_f1:.4f}"
        )

        logger.info(
            f"Test Weighted Precision  : "
            f"{weighted_precision:.4f}"
        )

        logger.info(
            f"Test Weighted Recall     : "
            f"{weighted_recall:.4f}"
        )

        logger.info(
            f"Test Weighted F1         : "
            f"{weighted_f1:.4f}"
        )

        logger.info(
            "\nClassification Report:\n"
            f"{report}"
        )

        logger.info(
            "\nConfusion Matrix:\n"
            f"{matrix}"
        )

        metrics = {
            "accuracy": accuracy,

            "macro_precision": (
                macro_precision
            ),

            "macro_recall": (
                macro_recall
            ),

            "macro_f1": macro_f1,

            "weighted_precision": (
                weighted_precision
            ),

            "weighted_recall": (
                weighted_recall
            ),

            "weighted_f1": (
                weighted_f1
            ),

            "classification_report": report,

            "confusion_matrix": matrix,
        }

        return metrics

    # ------------------------------------------------------------------
    # Save model and supporting objects
    # ------------------------------------------------------------------

    def save_model_artifacts(
        self,
        model: XGBClassifier,
        label_encoder: LabelEncoder,
        best_parameters: dict,
        metrics: dict,
    ) -> None:
        """
        Save everything needed for Part 3.

        article_type_xgboost.json
            The trained trees.
        article_type_label_encoder.pkl
            Name <-> number mapping (so 2 becomes "Tshirts").
        best_xgboost_parameters.pkl
            The winning hyperparameter dict.
        test_metrics.pkl
            Locked-test scores for the report / MLflow later.

        Part 3 will load the model + encoder, not the 100 labels, to
        predict the masked products.
        """

        logger.info(
            "Saving XGBoost model artifacts..."
        )

        # --------------------------------------------------------------
        # Save XGBoost model
        # --------------------------------------------------------------

        model_path = (
            self.output_dir
            / "article_type_xgboost.json"
        )

        model.save_model(
            model_path
        )

        # --------------------------------------------------------------
        # Save LabelEncoder
        # --------------------------------------------------------------

        label_encoder_path = (
            self.output_dir
            / "article_type_label_encoder.pkl"
        )

        joblib.dump(
            label_encoder,
            label_encoder_path,
        )

        # --------------------------------------------------------------
        # Save best hyperparameters
        # --------------------------------------------------------------

        parameter_path = (
            self.output_dir
            / "best_xgboost_parameters.pkl"
        )

        joblib.dump(
            best_parameters,
            parameter_path,
        )

        # --------------------------------------------------------------
        # Save evaluation metrics
        # --------------------------------------------------------------

        metrics_path = (
            self.output_dir
            / "test_metrics.pkl"
        )

        joblib.dump(
            metrics,
            metrics_path,
        )

        logger.info(
            f"Model saved to:\n{model_path}"
        )

        logger.info(
            f"Label encoder saved to:\n"
            f"{label_encoder_path}"
        )

        logger.info(
            f"Best parameters saved to:\n"
            f"{parameter_path}"
        )

        logger.info(
            f"Test metrics saved to:\n"
            f"{metrics_path}"
        )

    # ------------------------------------------------------------------
    # Run complete Part 2 pipeline
    # ------------------------------------------------------------------

    def run_model_development(
        self,
    ) -> None:
        """
        Execute Part 2 of ArticleType recovery.

        Workflow
        --------
        Development data
              ↓
        85% Train/Tune
        15% Locked Test
              ↓
        Stratified 3-Fold CV on 12k subsample
              ↓
        RandomizedSearchCV (6 configs)
              ↓
        Refit winner on full 85%
              ↓
        Locked Test Evaluation
              ↓
        Save model
        """

        logger.info("=" * 60)
        logger.info(
            "PART 2: XGBoost ArticleType Model Development"
        )
        logger.info("=" * 60)

        # --------------------------------------------------------------
        # Step 1
        # Load development data
        # --------------------------------------------------------------

        (
            embeddings,
            metadata,
        ) = self.load_development_data()

        # --------------------------------------------------------------
        # Step 2
        # Convert articleType names into numerical labels
        # --------------------------------------------------------------

        (
            y,
            label_encoder,
        ) = self.prepare_target(
            metadata
        )

        # --------------------------------------------------------------
        # Step 3
        # Create locked test set
        # --------------------------------------------------------------

        (
            X_train_tune,
            X_test,
            y_train_tune,
            y_test,
        ) = self.create_locked_test_split(
            embeddings,
            y,
        )

        # --------------------------------------------------------------
        # Step 4
        # Create base XGBoost model
        # --------------------------------------------------------------

        base_model = (
            self.create_xgboost_model()
        )

        # --------------------------------------------------------------
        # Step 5
        # Search on a stratified 12k subsample (18 fits), then refit
        # the winning parameters on ALL 85% training/tuning rows.
        # --------------------------------------------------------------

        search = self.tune_xgboost(
            base_model,
            X_train_tune,
            y_train_tune,
        )

        logger.info(
            "Refitting best parameters on the full 85% "
            "training/tuning set..."
        )

        # clone() copies the base XGBoost template without sharing memory.
        # set_params applies the winning combo from the search.
        # fit(...) trains the FINAL model on every training/tuning row.
        best_model = clone(base_model)
        best_model.set_params(**search.best_params_)
        best_model.fit(X_train_tune, y_train_tune)

        # --------------------------------------------------------------
        # Step 6
        # Evaluate exactly once on locked test set
        # --------------------------------------------------------------

        test_metrics = (
            self.evaluate_locked_test_set(
                best_model,
                X_test,
                y_test,
                label_encoder,
            )
        )

        # --------------------------------------------------------------
        # Step 7
        # Save everything needed for Part 3
        # --------------------------------------------------------------

        self.save_model_artifacts(
            model=best_model,
            label_encoder=label_encoder,
            best_parameters=(
                search.best_params_
            ),
            metrics=test_metrics,
        )

        logger.info("=" * 60)
        logger.info(
            "PART 2 COMPLETED SUCCESSFULLY"
        )
        logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Part 3: load locked model
    # ------------------------------------------------------------------

    def load_trained_model(
        self,
    ) -> tuple[XGBClassifier, LabelEncoder]:
        """
        Load the locked XGBoost model and articleType name mapping.

        Returns
        -------
        model : XGBClassifier
            Trees trained in Part 2. We do not train again here.
        label_encoder : LabelEncoder
            Turns class numbers back into names such as "Tshirts".

        Beginner note:
        XGBoost saves trees as JSON. We create an empty classifier
        and fill it with load_model(). The LabelEncoder is a pickle
        of the mapping Part 2 fitted on development articleType names.
        """

        model_path = (
            self.output_dir
            / "article_type_xgboost.json"
        )

        label_encoder_path = (
            self.output_dir
            / "article_type_label_encoder.pkl"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                "Trained XGBoost model not found:\n"
                f"{model_path}\n"
                "Run Part 2 before Part 3."
            )

        if not label_encoder_path.exists():

            raise FileNotFoundError(
                "Label encoder not found:\n"
                f"{label_encoder_path}\n"
                "Run Part 2 before Part 3."
            )

        logger.info(
            "Loading locked XGBoost model and label encoder..."
        )

        model = XGBClassifier()
        model.load_model(
            model_path
        )

        label_encoder = joblib.load(
            label_encoder_path
        )

        logger.info(
            f"Loaded model from:\n{model_path}"
        )

        logger.info(
            f"Loaded label encoder from:\n"
            f"{label_encoder_path}"
        )

        return model, label_encoder

    # ------------------------------------------------------------------
    # Part 3: load masked embeddings
    # ------------------------------------------------------------------

    def load_masked_embeddings(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Load the 100 held-out product IDs and fused vectors.

        Returns
        -------
        product_ids : 1D array of strings
        embeddings  : 2D array, shape (100, 2432)

        Beginner note:
        This file has NO articleType. That is the point of the demo:
        the model must recover the type from image + text embeddings.
        """

        masked_embedding_path = (
            self.output_dir
            / "masked_embeddings.npz"
        )

        if not masked_embedding_path.exists():

            raise FileNotFoundError(
                "Masked embeddings not found:\n"
                f"{masked_embedding_path}\n"
                "Run Part 1 before Part 3."
            )

        logger.info(
            "Loading masked product embeddings..."
        )

        embedding_data = np.load(
            masked_embedding_path,
            allow_pickle=True,
        )

        product_ids = (
            embedding_data["product_ids"]
            .astype(str)
        )

        embeddings = (
            embedding_data["embeddings"]
        )

        logger.info(
            f"Masked products        : "
            f"{len(product_ids):,}"
        )

        logger.info(
            f"Feature dimensions     : "
            f"{embeddings.shape[1]:,}"
        )

        return product_ids, embeddings

    # ------------------------------------------------------------------
    # Part 3: load private ground truth
    # ------------------------------------------------------------------

    def load_masked_ground_truth(
        self,
        product_ids: np.ndarray,
    ) -> pd.DataFrame:
        """
        Load the private true articleType for the 100 masked products.

        Used only AFTER prediction, to score recovery.
        Never passed into model.predict().
        """

        ground_truth_path = (
            self.output_dir
            / "masked_ground_truth.csv"
        )

        if not ground_truth_path.exists():

            raise FileNotFoundError(
                "Masked ground truth not found:\n"
                f"{ground_truth_path}\n"
                "Run Part 1 before Part 3."
            )

        logger.info(
            "Loading masked ground truth (scoring only)..."
        )

        ground_truth = pd.read_csv(
            ground_truth_path,
            low_memory=False,
        )

        ground_truth["id"] = (
            ground_truth["id"]
            .astype(str)
        )

        ground_truth_ids = (
            ground_truth["id"]
            .to_numpy()
        )

        if not np.array_equal(
            product_ids,
            ground_truth_ids,
        ):

            raise ValueError(
                "Masked embeddings and ground truth "
                "are not aligned by product ID."
            )

        if ground_truth["articleType"].isna().any():

            raise ValueError(
                "Missing articleType values found "
                "inside masked_ground_truth.csv."
            )

        return ground_truth

    # ------------------------------------------------------------------
    # Part 3: predict the 100 labels
    # ------------------------------------------------------------------

    def recover_masked_article_types(
        self,
        model: XGBClassifier,
        label_encoder: LabelEncoder,
        embeddings: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict articleType names for the 100 masked products.

        Returns
        -------
        predicted_names : 1D array of articleType strings
        confidence      : 1D array, highest class probability per product
        """

        logger.info(
            "Predicting articleType for 100 masked products..."
        )

        predicted_class_ids = model.predict(
            embeddings
        )

        predicted_names = (
            label_encoder.inverse_transform(
                predicted_class_ids
            )
        )

        predicted_probabilities = model.predict_proba(
            embeddings
        )

        confidence = (
            predicted_probabilities.max(
                axis=1
            )
        )

        logger.info(
            "Masked articleType predictions completed."
        )

        return predicted_names, confidence

    # ------------------------------------------------------------------
    # Part 3: score recovery
    # ------------------------------------------------------------------

    def evaluate_masked_recovery(
        self,
        true_names: np.ndarray,
        predicted_names: np.ndarray,
        label_encoder: LabelEncoder,
    ) -> dict:
        """
        Compare recovered articleType names to the private ground truth.

        Metrics match Part 2 so the 100-product demo can be reported
        next to the locked test scores.
        """

        logger.info("=" * 60)
        logger.info(
            "Evaluating recovery on 100 masked products..."
        )
        logger.info("=" * 60)

        accuracy = accuracy_score(
            true_names,
            predicted_names,
        )

        macro_f1 = f1_score(
            true_names,
            predicted_names,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            true_names,
            predicted_names,
            average="weighted",
            zero_division=0,
        )

        report = classification_report(
            true_names,
            predicted_names,
            labels=label_encoder.classes_,
            target_names=label_encoder.classes_,
            zero_division=0,
        )

        logger.info(
            f"Masked Accuracy          : "
            f"{accuracy:.4f}"
        )

        logger.info(
            f"Masked Macro F1          : "
            f"{macro_f1:.4f}"
        )

        logger.info(
            f"Masked Weighted F1       : "
            f"{weighted_f1:.4f}"
        )

        logger.info(
            "\nMasked Classification Report:\n"
            f"{report}"
        )

        metrics = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "n_masked": int(len(true_names)),
            "n_correct": int(
                (true_names == predicted_names).sum()
            ),
            "classification_report": report,
        }

        return metrics

    # ------------------------------------------------------------------
    # Part 3: save recovered table
    # ------------------------------------------------------------------

    def save_masked_recovery_results(
        self,
        product_ids: np.ndarray,
        true_names: np.ndarray,
        predicted_names: np.ndarray,
        confidence: np.ndarray,
        metrics: dict,
    ) -> None:
        """
        Save one row per masked product plus overall recovery metrics.
        """

        results = pd.DataFrame(
            {
                "id": product_ids,
                "true_articleType": true_names,
                "predicted_articleType": predicted_names,
                "confidence": confidence,
                "correct": (
                    true_names == predicted_names
                ),
            }
        )

        results_path = (
            self.output_dir
            / "masked_recovered_article_types.csv"
        )

        results.to_csv(
            results_path,
            index=False,
        )

        metrics_path = (
            self.output_dir
            / "masked_recovery_metrics.pkl"
        )

        joblib.dump(
            metrics,
            metrics_path,
        )

        logger.info(
            f"Recovered labels saved to:\n{results_path}"
        )

        logger.info(
            f"Recovery metrics saved to:\n{metrics_path}"
        )

    # ------------------------------------------------------------------
    # Run complete Part 3 pipeline
    # ------------------------------------------------------------------

    def run_masked_recovery(
        self,
    ) -> None:
        """
        Execute Part 3 of ArticleType recovery.

        Workflow
        --------
        Load locked model + label encoder
              ↓
        Load 100 masked embeddings (X only)
              ↓
        Predict articleType names
              ↓
        Score against masked_ground_truth.csv
              ↓
        Save recovered table and metrics
        """

        logger.info("=" * 60)
        logger.info(
            "PART 3: Recover articleType for 100 masked products"
        )
        logger.info("=" * 60)

        model, label_encoder = (
            self.load_trained_model()
        )

        product_ids, embeddings = (
            self.load_masked_embeddings()
        )

        ground_truth = (
            self.load_masked_ground_truth(
                product_ids
            )
        )

        predicted_names, confidence = (
            self.recover_masked_article_types(
                model,
                label_encoder,
                embeddings,
            )
        )

        true_names = (
            ground_truth["articleType"]
            .to_numpy()
        )

        metrics = self.evaluate_masked_recovery(
            true_names,
            predicted_names,
            label_encoder,
        )

        self.save_masked_recovery_results(
            product_ids=product_ids,
            true_names=true_names,
            predicted_names=predicted_names,
            confidence=confidence,
            metrics=metrics,
        )

        logger.info("=" * 60)
        logger.info(
            "PART 3 COMPLETED SUCCESSFULLY"
        )
        logger.info("=" * 60)

# This block runs only when you execute THIS file directly.
# Running the file still starts Part 2 (long CPU job).
# Part 3 is recovery.run_masked_recovery() after Part 2 has saved the model.

if __name__ == "__main__":

    recovery = ArticleTypeRecovery()

    recovery.run_model_development()


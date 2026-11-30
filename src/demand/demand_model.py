"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : demand_model.py

Purpose
-------
Train an XGBoost regression model to predict potential product demand from
observable retail information.

Part 1
------
1. Load synthetic product-week data.
2. Create relative_price.
3. Select model features and target.
4. Exclude simulator-internal / leakage variables.
5. Create chronological model-development and locked-test datasets.
6. Define expanding-window cross-validation folds.

Part 2
------
1. One-hot encode categoricals (fit on train fold only).
2. Sample 6 XGBoost hyperparameter sets.
3. Score each set on the 3 expanding-window folds (18 fits).
4. Pick the lowest mean CV MAE.
5. Save the CV table and winning parameters.

Locked-test evaluation and elasticity are later parts.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# This lets us write modern type hints such as tuple[pd.DataFrame, pd.Series].

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from config import config
from src.utils.logger import logger
from src.utils.tracking import tracked_run


class DemandModel:
    """
    Prepare product-week data for XGBoost demand prediction.

    Target
    ------
    potential_demand

    Main pricing features
    ---------------------
    base_price
    relative_price = selling_price / base_price

    Important
    ---------
    The model must NOT receive simulator-internal variables such as
    true_elasticity or price_effect.
    """

    def __init__(self) -> None:
        """
        Store paths, week cutoffs, and feature lists.

        Beginner note:
        __init__ does not train XGBoost. It only remembers where the
        CSV lives, where later artifacts will be saved, and which
        columns are allowed into the model.
        """

        logger.info(
            "Initializing XGBoost demand model..."
        )

        # ==============================================================
        # Input
        # ==============================================================
        # 312,000 product-week rows from retail_simulator.py.

        self.input_path = (
            config.paths.synthetic_data
            / "retail_transactions.csv"
        )

        # ==============================================================
        # Output
        # ==============================================================
        # Part 2 will save the fitted model and metrics here.

        self.output_dir = (
            config.paths.processed_data
            / "demand_model"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ==============================================================
        # Time Split
        # ==============================================================
        # These numbers split by CALENDAR WEEK, not by random rows.
        # Every product in week 40 goes to the same side of the split.

        # Weeks 1–85:
        # Used for model development / cross-validation.
        # Year-1 Christmas (weeks 50–52) is inside this window.
        self.development_end_week = 85

        # Weeks 86–104:
        # Completely locked until final evaluation.
        # Year-2 Christmas (weeks 102–104) lives here.
        self.test_start_week = 86

        # ==============================================================
        # Model Features
        # ==============================================================
        # Only columns a retailer could know before seeing sales.
        # promotion_flag is omitted on purpose: a promo already shows
        # up as relative_price ≈ 0.80.

        # Categorical features.
        # XGBoost in Part 2 will need these encoded as numbers.
        self.categorical_features = [
            "articleType",
            "gender",
            "catalog_season",
            "current_season",
        ]

        # Numerical / binary features.
        # simulation_week is 1, 2, ... 104 (a time index).
        # It can capture a slow trend; it is NOT the repeating
        # week-of-year 1–52 calendar.
        self.numeric_features = [
            "base_price",
            "relative_price",
            "christmas_flag",
            "simulation_week",
        ]

        # What XGBoost will predict.
        # potential_demand = unconstrained demand, before inventory.
        self.target_column = (
            "potential_demand"
        )

    # ==================================================================
    # Load Data
    # ==================================================================

    def load_data(
        self,
    ) -> pd.DataFrame:
        """
        Load synthetic product-week retail data.

        Beginner note:
        This is the INPUT table only. We do not drop columns here.
        Later methods choose which columns become X vs y.
        """

        logger.info(
            "Loading synthetic retail transactions..."
        )

        if not self.input_path.exists():

            raise FileNotFoundError(
                "Synthetic retail dataset not found:\n"
                f"{self.input_path}"
            )

        data = pd.read_csv(
            self.input_path,
            low_memory=False,
        )

        logger.info(
            f"Rows loaded       : {len(data):,}"
        )

        logger.info(
            f"Unique products   : "
            f"{data['product_id'].nunique():,}"
        )

        logger.info(
            f"ArticleTypes      : "
            f"{data['articleType'].nunique():,}"
        )

        logger.info(
            f"Simulation weeks  : "
            f"{data['simulation_week'].nunique():,}"
        )

        return data

    # ==================================================================
    # Validate Required Columns
    # ==================================================================

    def validate_columns(
        self,
        data: pd.DataFrame,
    ) -> None:
        """
        Confirm that all required modelling variables are available.
        """

        required_columns = {
            "product_id",
            "simulation_week",
            "articleType",
            "gender",
            "catalog_season",
            "current_season",
            "christmas_flag",
            "base_price",
            "selling_price",
            "potential_demand",
        }

        missing_columns = (
            required_columns
            - set(data.columns)
        )

        # Set difference: names we need that the CSV does not have.
        # An empty set is False in an if, so we only raise when
        # at least one required name is missing.

        if missing_columns:

            raise ValueError(
                "Required demand-model columns missing:\n"
                f"{sorted(missing_columns)}"
            )

        logger.info(
            "Required-column validation passed."
        )

    # ==================================================================
    # Prepare Model Variables
    # ==================================================================

    def prepare_features(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create model-ready observable variables.

        relative_price
        --------------
        selling_price / base_price

        Example
        -------
        Base price    = $100
        Selling price = $95

        relative_price = 0.95

        This is more useful for elasticity than raw dollar price alone
        because it represents percentage movement relative to the
        product's normal/reference price.
        """

        logger.info(
            "Preparing demand-model features..."
        )

        data = data.copy()

        # .copy() so we do not accidentally edit the original table
        # that load_data() returned (relative_price is a NEW column).

        # --------------------------------------------------------------
        # Basic validity checks
        # --------------------------------------------------------------

        if (
            data["base_price"] <= 0
        ).any():

            raise ValueError(
                "Non-positive base prices found."
            )

        if (
            data["selling_price"] <= 0
        ).any():

            raise ValueError(
                "Non-positive selling prices found."
            )

        if (
            data["potential_demand"] < 0
        ).any():

            raise ValueError(
                "Negative potential demand found."
            )

        # --------------------------------------------------------------
        # Relative Price
        # --------------------------------------------------------------

        data["relative_price"] = (
            data["selling_price"]
            / data["base_price"]
        )

        # Examples:
        # $95 / $100 = 0.95  (5% below the tag)
        # $100 / $100 = 1.00 (at the tag)
        # $105 / $100 = 1.05 (5% above the tag)
        # $80 / $100 = 0.80  (promo week)

        # --------------------------------------------------------------
        # Convert Christmas flag to integer
        # --------------------------------------------------------------
        # CSV may store True/False. XGBoost wants 1/0 numbers.

        data["christmas_flag"] = (
            data["christmas_flag"]
            .astype(int)
        )

        # --------------------------------------------------------------
        # Leakage reminder
        # --------------------------------------------------------------
        #
        # These variables may exist in the CSV, but they are deliberately
        # NOT included in self.numeric_features / categorical_features:
        #
        # true_elasticity
        # price_effect
        # season_multiplier
        # holiday_multiplier
        # baseline_demand
        # product_id
        # units_sold
        #
        # potential_demand is the TARGET, not a feature.
        #

        logger.info(
            "Feature preparation completed."
        )

        return data

    # ==================================================================
    # Create X and y
    # ==================================================================

    def create_model_data(
        self,
        data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Separate predictors X from target y.

        Beginner note:
        X is a table of features (one row per product-week).
        y is a single column: potential_demand for that same row.
        Row i of X must belong to row i of y.
        """

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        X = data[
            feature_columns
        ].copy()

        y = data[
            self.target_column
        ].copy()

        logger.info(
            f"Model features: {feature_columns}"
        )

        logger.info(
            f"Target: {self.target_column}"
        )

        logger.info(
            f"X shape: {X.shape}"
        )

        logger.info(
            f"y shape: {y.shape}"
        )

        return X, y

    # ==================================================================
    # Chronological Development / Test Split
    # ==================================================================

    def create_time_split(
        self,
        data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split by simulation_week rather than randomly by row.

        Development:
            Weeks 1–85

        Locked Test:
            Weeks 86–104

        All 3,000 products from a particular week stay together.
        """

        logger.info(
            "Creating chronological development/test split..."
        )

        development_data = data[
            data["simulation_week"]
            <= self.development_end_week
        ].copy()

        # Boolean mask: keep every ROW whose week is 1, 2, ... 85.
        # All ~3,000 products in week 50 stay in development together.

        test_data = data[
            data["simulation_week"]
            >= self.test_start_week
        ].copy()

        # --------------------------------------------------------------
        # Safety checks
        # --------------------------------------------------------------

        development_weeks = set(
            development_data[
                "simulation_week"
            ].unique()
        )

        test_weeks = set(
            test_data[
                "simulation_week"
            ].unique()
        )

        # There must be no overlapping weeks.
        # & on two Python sets = intersection. If week 85 appeared in
        # BOTH piles, we would have leaked development into test.

        if (
            development_weeks
            & test_weeks
        ):

            raise ValueError(
                "Development and test periods overlap."
            )

        logger.info(
            f"Development weeks : "
            f"{development_data['simulation_week'].min()}–"
            f"{development_data['simulation_week'].max()}"
        )

        logger.info(
            f"Development rows  : "
            f"{len(development_data):,}"
        )

        logger.info(
            f"Locked test weeks : "
            f"{test_data['simulation_week'].min()}–"
            f"{test_data['simulation_week'].max()}"
        )

        logger.info(
            f"Locked test rows  : "
            f"{len(test_data):,}"
        )

        return (
            development_data,
            test_data,
        )

    # ==================================================================
    # Expanding-Window Cross-Validation Folds
    # ==================================================================

    def create_cv_folds(
        self,
        development_data: pd.DataFrame,
    ) -> list[dict]:
        """
        Define three expanding-window time-based validation folds.

        Fold 1
        ------
        Train      : Weeks 1–40
        Validation : Weeks 41–55

        Fold 2
        ------
        Train      : Weeks 1–55
        Validation : Weeks 56–70

        Fold 3
        ------
        Train      : Weeks 1–70
        Validation : Weeks 71–85

        Beginner note:
        "Expanding window" means the training history GROWS each fold,
        and the validation block always sits AFTER the training weeks.
        We never train on week 80 and validate on week 20.

        The indices stored below are row positions inside
        development_data (0, 1, 2, ...), not week numbers.
        Part 2 can pass those index arrays into sklearn / XGBoost.
        """

        logger.info(
            "Creating expanding-window CV folds..."
        )

        fold_definitions = [
            {
                "fold": 1,
                "train_start": 1,
                "train_end": 40,
                "validation_start": 41,
                "validation_end": 55,
            },
            {
                "fold": 2,
                "train_start": 1,
                "train_end": 55,
                "validation_start": 56,
                "validation_end": 70,
            },
            {
                "fold": 3,
                "train_start": 1,
                "train_end": 70,
                "validation_start": 71,
                "validation_end": 85,
            },
        ]

        cv_folds = []

        for definition in fold_definitions:

            train_mask = (
                (
                    development_data[
                        "simulation_week"
                    ]
                    >= definition[
                        "train_start"
                    ]
                )
                &
                (
                    development_data[
                        "simulation_week"
                    ]
                    <= definition[
                        "train_end"
                    ]
                )
            )

            validation_mask = (
                (
                    development_data[
                        "simulation_week"
                    ]
                    >= definition[
                        "validation_start"
                    ]
                )
                &
                (
                    development_data[
                        "simulation_week"
                    ]
                    <= definition[
                        "validation_end"
                    ]
                )
            )

            train_indices = np.where(
                train_mask.to_numpy()
            )[0]

            # np.where(True/False array)[0] = the integer positions
            # where the mask is True. Example: if weeks 1–40 occupy
            # rows 0..119999 of development_data, train_indices is
            # those 120,000 integers.

            validation_indices = np.where(
                validation_mask.to_numpy()
            )[0]

            cv_folds.append(
                {
                    "fold": definition["fold"],
                    "train_indices": train_indices,
                    "validation_indices": (
                        validation_indices
                    ),
                    "train_weeks": (
                        definition["train_start"],
                        definition["train_end"],
                    ),
                    "validation_weeks": (
                        definition[
                            "validation_start"
                        ],
                        definition[
                            "validation_end"
                        ],
                    ),
                }
            )

            logger.info(
                f"Fold {definition['fold']} | "
                f"Train weeks "
                f"{definition['train_start']}–"
                f"{definition['train_end']} "
                f"({len(train_indices):,} rows) | "
                f"Validation weeks "
                f"{definition['validation_start']}–"
                f"{definition['validation_end']} "
                f"({len(validation_indices):,} rows)"
            )

        return cv_folds

    # ==================================================================
    # Run Part 1
    # ==================================================================

    def run_data_preparation(
        self,
    ) -> None:
        """
        Run Part 1 of the XGBoost demand-model pipeline.

        Workflow
        --------
        Load CSV
              ↓
        Check required columns
              ↓
        Add relative_price, convert christmas_flag
              ↓
        Split weeks 1–85 vs 86–104
              ↓
        Build X/y for each split (logged; Part 2 will train)
              ↓
        Build 3 expanding CV fold index lists

        Returns
        -------
        development_data, test_data, cv_folds
        """

        logger.info("=" * 60)
        logger.info(
            "PART 1: DEMAND MODEL DATA PREPARATION"
        )
        logger.info("=" * 60)

        # Step 1
        data = self.load_data()

        # Step 2
        self.validate_columns(
            data
        )

        # Step 3
        data = self.prepare_features(
            data
        )

        # Step 4
        (
            development_data,
            test_data,
        ) = self.create_time_split(
            data
        )

        # Step 5
        # X/y are built here so we can log shapes. Part 2 will keep
        # these objects (or rebuild them) for actual XGBoost fitting.
        self.create_model_data(
            development_data
        )

        self.create_model_data(
            test_data
        )

        # Step 6
        cv_folds = (
            self.create_cv_folds(
                development_data
            )
        )

        logger.info(
            f"Total CV folds created: "
            f"{len(cv_folds)}"
        )

        logger.info("=" * 60)
        logger.info(
            "PART 1 COMPLETED SUCCESSFULLY"
        )
        logger.info("=" * 60)

        return (
            development_data,
            test_data,
            cv_folds,
        )

    # ==================================================================
    # PART 2
    # XGBoost Hyperparameter Search
    # ==================================================================

    def create_preprocessor(
        self,
    ) -> ColumnTransformer:
        """
        Create preprocessing for XGBoost.

        Categorical variables such as articleType and season cannot be
        passed directly as text, so they are one-hot encoded.

        Numerical variables are passed through unchanged.

        Beginner note:
        OneHotEncoder turns "Tshirts" into a column of 0/1 flags.
        handle_unknown="ignore" means a category that appears only in
        validation gets all zeros instead of crashing.
        "passthrough" leaves numbers like relative_price as they are.
        """

        categorical_transformer = (
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            )
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    categorical_transformer,
                    self.categorical_features,
                ),
                (
                    "numeric",
                    "passthrough",
                    self.numeric_features,
                ),
            ]
        )

        return preprocessor

    @staticmethod
    def compute_regression_metrics(
        y_true: pd.Series | np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """
        MAE, RMSE, and R² for one prediction set.
        """

        mae = mean_absolute_error(
            y_true,
            y_pred,
        )

        rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        )

        r2 = r2_score(
            y_true,
            y_pred,
        )

        return {
            "mae": float(mae),
            "rmse": rmse,
            "r2": float(r2),
        }

    def log_split_metrics(
        self,
        split_name: str,
        metrics: dict[str, float],
    ) -> None:
        """Write MAE / RMSE / R² for train, validation, or test."""

        logger.info(
            f"{split_name} | "
            f"MAE={metrics['mae']:.4f} | "
            f"RMSE={metrics['rmse']:.4f} | "
            f"R²={metrics['r2']:.4f}"
        )


    # ==================================================================
    # Hyperparameter Search Space
    # ==================================================================

    def get_parameter_candidates(
        self,
    ) -> list[dict]:
        """
        Generate a small randomized set of XGBoost configurations.

        We deliberately keep this search small because:
        - dataset contains 255,000 development rows,
        - every configuration is evaluated on 3 temporal folds,
        - the project is being run on a laptop.

        6 configurations x 3 folds = 18 model fits.
        """

        # Each list is the allowed values for that XGBoost setting.
        # ParameterSampler will pick 6 random COMBINATIONS, not every
        # combination (that would be 4*4*4*3*3*3*3 = 5,184 configs).

        parameter_space = {
            "n_estimators": [
                150,
                200,
                250,
                300,
            ],

            "max_depth": [
                4,
                5,
                6,
                7,
            ],

            "learning_rate": [
                0.03,
                0.05,
                0.08,
                0.10,
            ],

            "subsample": [
                0.8,
                0.9,
                1.0,
            ],

            "colsample_bytree": [
                0.8,
                0.9,
                1.0,
            ],

            "min_child_weight": [
                1,
                3,
                5,
            ],

            # L2 penalty on leaf weights. Larger values make the
            # trees more conservative (less likely to overfit).
            "reg_lambda": [
                1.0,
                5.0,
                10.0,
            ],
        }

        candidates = list(
            ParameterSampler(
                parameter_space,
                n_iter=6,
                random_state=config.project.random_seed,
            )
        )

        return candidates


    # ==================================================================
    # Evaluate One Hyperparameter Configuration
    # ==================================================================

    def evaluate_candidate(
        self,
        development_data: pd.DataFrame,
        cv_folds: list[dict],
        params: dict,
        candidate_number: int,
    ) -> dict:
        """
        Evaluate one XGBoost hyperparameter configuration across
        all three expanding-window folds.

        IMPORTANT
        ---------
        Each fold follows:

            historical weeks
                  ↓
               training

            immediately following weeks
                  ↓
              validation

        No future observations enter the training period.
        """

        logger.info("=" * 60)

        logger.info(
            f"Testing candidate {candidate_number}"
        )

        logger.info(
            f"Parameters: {params}"
        )

        fold_results = []

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        # --------------------------------------------------------------
        # Evaluate the candidate on every temporal fold
        # --------------------------------------------------------------

        for fold_info in cv_folds:

            fold_number = (
                fold_info["fold"]
            )

            train_indices = (
                fold_info["train_indices"]
            )

            validation_indices = (
                fold_info["validation_indices"]
            )

            logger.info(
                f"Candidate {candidate_number} | "
                f"Fold {fold_number}"
            )

            # ----------------------------------------------------------
            # Extract fold data
            # ----------------------------------------------------------

            train_data = (
                development_data
                .iloc[train_indices]
                .copy()
            )

            # iloc[indices] = take those ROW POSITIONS from Part 1's
            # fold lists. Fold 1 train is weeks 1-40 of development_data.

            validation_data = (
                development_data
                .iloc[validation_indices]
                .copy()
            )

            X_train = train_data[
                feature_columns
            ].copy()

            y_train = train_data[
                self.target_column
            ].copy()

            X_validation = validation_data[
                feature_columns
            ].copy()

            y_validation = validation_data[
                self.target_column
            ].copy()

            # ----------------------------------------------------------
            # Fit preprocessing ONLY on the training fold
            #
            # This is important.
            #
            # Validation data must not influence how preprocessing
            # is learned.
            # ----------------------------------------------------------

            preprocessor = (
                self.create_preprocessor()
            )

            X_train_processed = (
                preprocessor.fit_transform(
                    X_train
                )
            )

            # fit_transform: LEARN the one-hot columns from TRAIN only,
            # then transform train. transform() on validation uses the
            # SAME columns. We never fit on validation or locked test.

            X_validation_processed = (
                preprocessor.transform(
                    X_validation
                )
            )

            # ----------------------------------------------------------
            # XGBoost Regression Model
            # ----------------------------------------------------------

            model = XGBRegressor(
                objective="reg:squarederror",

                random_state=(
                    config.project.random_seed
                ),

                # n_jobs=2 matches the laptop setup used in articleType
                # recovery. tree_method="hist" is a faster histogram split.
                n_jobs=2,

                tree_method="hist",

                **params,
            )

            # ----------------------------------------------------------
            # Train
            # ----------------------------------------------------------

            model.fit(
                X_train_processed,
                y_train,
            )

            train_predictions = model.predict(
                X_train_processed
            )

            validation_predictions = model.predict(
                X_validation_processed
            )

            train_metrics = (
                self.compute_regression_metrics(
                    y_train,
                    train_predictions,
                )
            )

            validation_metrics = (
                self.compute_regression_metrics(
                    y_validation,
                    validation_predictions,
                )
            )

            self.log_split_metrics(
                f"Fold {fold_number} TRAIN",
                train_metrics,
            )

            self.log_split_metrics(
                f"Fold {fold_number} VALIDATE",
                validation_metrics,
            )

            fold_results.append(
                {
                    "fold": fold_number,
                    "train_mae": train_metrics["mae"],
                    "train_rmse": train_metrics["rmse"],
                    "train_r2": train_metrics["r2"],
                    "val_mae": validation_metrics["mae"],
                    "val_rmse": validation_metrics["rmse"],
                    "val_r2": validation_metrics["r2"],
                }
            )

        # --------------------------------------------------------------
        # Average performance across the three temporal folds
        # --------------------------------------------------------------

        mean_train_mae = np.mean(
            [
                result["train_mae"]
                for result in fold_results
            ]
        )

        mean_train_rmse = np.mean(
            [
                result["train_rmse"]
                for result in fold_results
            ]
        )

        mean_train_r2 = np.mean(
            [
                result["train_r2"]
                for result in fold_results
            ]
        )

        mean_val_mae = np.mean(
            [
                result["val_mae"]
                for result in fold_results
            ]
        )

        mean_val_rmse = np.mean(
            [
                result["val_rmse"]
                for result in fold_results
            ]
        )

        mean_val_r2 = np.mean(
            [
                result["val_r2"]
                for result in fold_results
            ]
        )

        logger.info(
            f"Candidate {candidate_number} "
            f"CV TRAIN average | "
            f"MAE={mean_train_mae:.4f} | "
            f"RMSE={mean_train_rmse:.4f} | "
            f"R²={mean_train_r2:.4f}"
        )

        logger.info(
            f"Candidate {candidate_number} "
            f"CV VALIDATE average | "
            f"MAE={mean_val_mae:.4f} | "
            f"RMSE={mean_val_rmse:.4f} | "
            f"R²={mean_val_r2:.4f}"
        )

        return {
            "candidate": candidate_number,

            **params,

            "mean_cv_train_mae": mean_train_mae,
            "mean_cv_train_rmse": mean_train_rmse,
            "mean_cv_train_r2": mean_train_r2,
            "mean_cv_mae": mean_val_mae,
            "mean_cv_rmse": mean_val_rmse,
            "mean_cv_r2": mean_val_r2,
            "mean_cv_val_mae": mean_val_mae,
            "mean_cv_val_rmse": mean_val_rmse,
            "mean_cv_val_r2": mean_val_r2,

            "fold_results": fold_results,
        }


    # ==================================================================
    # Run Hyperparameter Search
    # ==================================================================

    def run_hyperparameter_search(
        self,
        development_data: pd.DataFrame,
        cv_folds: list[dict],
        test_data: pd.DataFrame,
    ) -> tuple[dict, pd.DataFrame, dict]:
        """
        Evaluate all candidate configurations.

        The winning configuration is selected using the lowest
        average temporal-CV validation MAE.

        After the search, the winner is refit on ALL development
        weeks 1-85. We then report MAE/RMSE/R² on:
            train  = weeks 1-85 (same data the final model saw)
            test   = locked weeks 86-104 (once only)
        """

        logger.info("=" * 60)
        logger.info(
            "PART 2: XGBOOST HYPERPARAMETER SEARCH"
        )
        logger.info("=" * 60)

        candidates = (
            self.get_parameter_candidates()
        )

        logger.info(
            f"Hyperparameter candidates: "
            f"{len(candidates)}"
        )

        logger.info(
            f"CV folds per candidate: "
            f"{len(cv_folds)}"
        )

        logger.info(
            f"Total model fits: "
            f"{len(candidates) * len(cv_folds)}"
        )

        all_results = []

        for candidate_number, params in enumerate(
            candidates,
            start=1,
        ):

            result = self.evaluate_candidate(
                development_data=(
                    development_data
                ),
                cv_folds=cv_folds,
                params=params,
                candidate_number=(
                    candidate_number
                ),
            )

            all_results.append(
                result
            )

        # --------------------------------------------------------------
        # Create summary table
        # --------------------------------------------------------------

        summary_rows = []

        for result in all_results:

            summary_rows.append(
                {
                    key: value
                    for key, value
                    in result.items()
                    if key != "fold_results"
                }
            )

        results_df = pd.DataFrame(
            summary_rows
        )

        # Lowest MAE = best.
        # MAE is "on average, how many demand units are we off?"
        # We pick the candidate with the smallest mean_cv_mae.

        results_df = (
            results_df
            .sort_values(
                by="mean_cv_mae",
                ascending=True,
            )
            .reset_index(
                drop=True
            )
        )

        # --------------------------------------------------------------
        # Winning configuration
        # --------------------------------------------------------------

        best_candidate_number = int(
            results_df.iloc[0][
                "candidate"
            ]
        )

        best_result = next(
            result
            for result in all_results
            if result["candidate"]
            == best_candidate_number
        )

        best_params = {
            key: value
            for key, value
            in best_result.items()
            if key
            not in {
                "candidate",
                "mean_cv_train_mae",
                "mean_cv_train_rmse",
                "mean_cv_train_r2",
                "mean_cv_mae",
                "mean_cv_rmse",
                "mean_cv_r2",
                "mean_cv_val_mae",
                "mean_cv_val_rmse",
                "mean_cv_val_r2",
                "fold_results",
            }
        }

        logger.info("=" * 60)

        logger.info(
            "BEST XGBOOST CONFIGURATION"
        )

        logger.info(
            f"Candidate: "
            f"{best_candidate_number}"
        )

        logger.info(
            f"Parameters: "
            f"{best_params}"
        )

        logger.info(
            f"Mean CV TRAIN MAE / RMSE / R² : "
            f"{best_result['mean_cv_train_mae']:.4f} / "
            f"{best_result['mean_cv_train_rmse']:.4f} / "
            f"{best_result['mean_cv_train_r2']:.4f}"
        )

        logger.info(
            f"Mean CV VALIDATE MAE / RMSE / R² : "
            f"{best_result['mean_cv_val_mae']:.4f} / "
            f"{best_result['mean_cv_val_rmse']:.4f} / "
            f"{best_result['mean_cv_val_r2']:.4f}"
        )

        logger.info("=" * 60)

        # --------------------------------------------------------------
        # Save summary CSV
        # --------------------------------------------------------------

        search_results_path = (
            self.output_dir
            / "xgboost_cv_results.csv"
        )

        results_df.to_csv(
            search_results_path,
            index=False,
        )

        logger.info(
            "CV results saved to:\n"
            f"{search_results_path}"
        )

        # --------------------------------------------------------------
        # Save winning parameters
        # --------------------------------------------------------------

        best_params_path = (
            self.output_dir
            / "best_xgboost_params.json"
        )

        with open(
            best_params_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    key: (
                        value.item()
                        if hasattr(value, "item")
                        else value
                    )
                    for key, value
                    in best_params.items()
                },
                file,
                indent=4,
            )

        logger.info(
            "Best parameters saved to:\n"
            f"{best_params_path}"
        )

        # --------------------------------------------------------------
        # Final model: train on weeks 1-85, score locked test 86-104
        # The locked test is NOT used to pick hyperparameters.
        # --------------------------------------------------------------

        logger.info(
            "Fitting winning configuration on all "
            "development weeks 1-85..."
        )

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        X_train = development_data[
            feature_columns
        ].copy()

        y_train = development_data[
            self.target_column
        ].copy()

        X_test = test_data[
            feature_columns
        ].copy()

        y_test = test_data[
            self.target_column
        ].copy()

        final_preprocessor = (
            self.create_preprocessor()
        )

        X_train_processed = (
            final_preprocessor.fit_transform(
                X_train
            )
        )

        X_test_processed = (
            final_preprocessor.transform(
                X_test
            )
        )

        final_model = XGBRegressor(
            objective="reg:squarederror",
            random_state=(
                config.project.random_seed
            ),
            n_jobs=2,
            tree_method="hist",
            **best_params,
        )

        final_model.fit(
            X_train_processed,
            y_train,
        )

        train_metrics = (
            self.compute_regression_metrics(
                y_train,
                final_model.predict(
                    X_train_processed
                ),
            )
        )

        test_metrics = (
            self.compute_regression_metrics(
                y_test,
                final_model.predict(
                    X_test_processed
                ),
            )
        )

        logger.info("=" * 60)
        logger.info(
            "FINAL MODEL METRICS "
            "(winner refit on weeks 1-85)"
        )
        logger.info("=" * 60)

        self.log_split_metrics(
            "TRAIN (weeks 1-85)",
            train_metrics,
        )

        logger.info(
            "VALIDATE = mean expanding-window CV "
            "(see Mean CV VALIDATE above; not a third random split)"
        )

        self.log_split_metrics(
            "Mean CV VALIDATE",
            {
                "mae": best_result["mean_cv_val_mae"],
                "rmse": best_result["mean_cv_val_rmse"],
                "r2": best_result["mean_cv_val_r2"],
            },
        )

        self.log_split_metrics(
            "LOCKED TEST (weeks 86-104)",
            test_metrics,
        )

        final_metrics = {
            "train": train_metrics,
            "validate_cv": {
                "mae": float(
                    best_result["mean_cv_val_mae"]
                ),
                "rmse": float(
                    best_result["mean_cv_val_rmse"]
                ),
                "r2": float(
                    best_result["mean_cv_val_r2"]
                ),
            },
            "test": test_metrics,
        }

        metrics_path = (
            self.output_dir
            / "xgboost_split_metrics.json"
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                final_metrics,
                file,
                indent=4,
            )

        logger.info(
            "Split metrics saved to:\n"
            f"{metrics_path}"
        )

        joblib.dump(
            final_preprocessor,
            self.output_dir
            / "demand_preprocessor.pkl",
        )

        joblib.dump(
            final_model,
            self.output_dir
            / "demand_xgboost.pkl",
        )

        logger.info(
            "Saved demand_preprocessor.pkl and demand_xgboost.pkl"
        )

        # Experiment tracking (MLflow). A no-op when MLflow is not
        # installed, so training never depends on it.
        self.track_experiment(
            best_params,
            results_df,
            final_metrics,
        )

        logger.info("=" * 60)
        logger.info(
            "PART 2 COMPLETED SUCCESSFULLY"
        )
        logger.info("=" * 60)

        return (
            best_params,
            results_df,
            final_metrics,
        )

    # ------------------------------------------------------------------
    # Experiment tracking
    # ------------------------------------------------------------------

    def track_experiment(
        self,
        best_params: dict,
        results_df: pd.DataFrame,
        final_metrics: dict,
    ) -> None:
        """
        Log the search and the final model to MLflow (./mlruns).

        One run per hyperparameter candidate (its mean CV scores), so the
        MLflow UI can compare them, plus one "final" run with the winner's
        parameters, train / CV / locked-test metrics and the saved files.

        Beginner note:
        Browse the runs with:  mlflow ui --backend-store-uri ./mlruns
        """

        experiment = "Demand Model"

        for row in results_df.to_dict("records"):
            with tracked_run(
                f"demand-candidate-{int(row['candidate'])}",
                experiment=experiment,
                tags={"stage": "cv-search"},
            ) as run:
                run.log_params(
                    {key: row[key] for key in best_params}
                )
                run.log_metrics(
                    {
                        key: value
                        for key, value in row.items()
                        if key.startswith("mean_cv_")
                    }
                )

        with tracked_run(
            "demand-xgboost-final",
            experiment=experiment,
            tags={
                "stage": "final",
                "target": "potential_demand",
            },
        ) as run:
            run.log_params(
                {
                    **best_params,
                    "train_weeks": "1-85",
                    "locked_test_weeks": "86-104",
                    "cv": "expanding window, 3 folds",
                }
            )
            run.log_metrics(
                {
                    f"{split}_{metric}": value
                    for split, metrics in final_metrics.items()
                    for metric, value in metrics.items()
                }
            )
            for name in (
                "xgboost_split_metrics.json",
                "best_xgboost_params.json",
                "xgboost_cv_results.csv",
                "demand_xgboost.pkl",
                "demand_preprocessor.pkl",
            ):
                run.log_artifact(self.output_dir / name)


if __name__ == "__main__":

    demand_model = DemandModel()

    (
        development_data,
        test_data,
        cv_folds,
    ) = demand_model.run_data_preparation()

    demand_model.run_hyperparameter_search(
        development_data=development_data,
        cv_folds=cv_folds,
        test_data=test_data,
    )
"""
===============================================================================
Project : Multimodal Demand Intelligence Engine
File    : shap_analysis.py

Purpose
-------
Explain the final trained XGBoost demand model using SHAP.

This script DOES NOT train or tune the model.

Workflow
--------
1. Load final XGBoost demand model.
2. Load fitted preprocessing pipeline.
3. Load locked test observations: Weeks 86-104.
4. Draw a 25,000-row articleType-stratified sample.
5. Transform features using the existing fitted preprocessor.
6. Calculate SHAP values using TreeExplainer.
7. Save encoded-feature importance.
8. Aggregate one-hot encoded features back to business-level variables.
9. Analyze relative_price SHAP behaviour.
10. Christmas counterfactual lift (flag 0 vs 1, other features fixed).
11. Save one local prediction explanation.
12. Sample QA: articleType shares plus week / Christmas / price checks.

No plots are produced.

===============================================================================
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from xgboost import XGBRegressor

from config import config
from src.utils.logger import logger


class SHAPAnalysis:
    """
    Explain the final XGBoost potential-demand model.
    """

    def __init__(self) -> None:

        logger.info(
            "Initializing SHAP analysis..."
        )

        # ==================================================================
        # Input synthetic dataset
        # ==================================================================

        self.synthetic_data_path = (
            config.paths.synthetic_data
            / "retail_transactions.csv"
        )

        # ==================================================================
        # Final demand-model artifacts
        # ==================================================================

        self.demand_model_dir = (
            config.paths.processed_data
            / "demand_model"
        )

        # These names must match demand_model.py:
        #   demand_preprocessor.pkl
        #   demand_xgboost.pkl

        self.preprocessor_path = (
            self.demand_model_dir
            / "demand_preprocessor.pkl"
        )

        self.model_path = (
            self.demand_model_dir
            / "demand_xgboost.pkl"
        )

        # ==================================================================
        # SHAP output directory
        # ==================================================================

        self.output_dir = (
            self.demand_model_dir
            / "shap"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ==================================================================
        # Locked test period
        # ==================================================================

        self.test_start_week = 86

        # ==================================================================
        # SHAP sample
        # ==================================================================

        self.shap_sample_size = 25000

        self.random_seed = (
            config.project.random_seed
        )

        # ==================================================================
        # EXACT same features as demand_model.py
        # ==================================================================

        self.categorical_features = [
            "articleType",
            "gender",
            "catalog_season",
            "current_season",
        ]

        self.numeric_features = [
            "base_price",
            "relative_price",
            "christmas_flag",
            "simulation_week",
        ]

    # ==================================================================
    # Load Data
    # ==================================================================

    def load_data(
        self,
    ) -> pd.DataFrame:
        """
        Load the full synthetic retail dataset.
        """

        logger.info(
            "Loading synthetic retail dataset..."
        )

        if not self.synthetic_data_path.exists():

            raise FileNotFoundError(
                "Synthetic retail dataset not found:\n"
                f"{self.synthetic_data_path}"
            )

        data = pd.read_csv(
            self.synthetic_data_path,
            low_memory=False,
        )

        logger.info(
            f"Rows loaded      : {len(data):,}"
        )

        logger.info(
            f"Unique products  : "
            f"{data['product_id'].nunique():,}"
        )

        logger.info(
            f"ArticleTypes     : "
            f"{data['articleType'].nunique():,}"
        )

        return data

    # ==================================================================
    # Prepare Features
    # ==================================================================

    def prepare_features(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Recreate relative_price exactly as in demand_model.py.
        """

        logger.info(
            "Preparing SHAP features..."
        )

        data = data.copy()

        if (
            data["base_price"] <= 0
        ).any():

            raise ValueError(
                "Non-positive base prices found."
            )

        data["relative_price"] = (
            data["selling_price"]
            / data["base_price"]
        )

        data["christmas_flag"] = (
            data["christmas_flag"]
            .astype(int)
        )

        return data

    # ==================================================================
    # Get Locked Test Set
    # ==================================================================

    def get_locked_test_data(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Keep only the locked future test period: Weeks 86-104.
        """

        logger.info(
            "Selecting locked-test observations..."
        )

        test_data = data[
            data["simulation_week"]
            >= self.test_start_week
        ].copy()

        if test_data.empty:

            raise ValueError(
                "Locked test data is empty."
            )

        logger.info(
            f"Locked-test rows  : "
            f"{len(test_data):,}"
        )

        logger.info(
            f"Test weeks        : "
            f"{test_data['simulation_week'].min()}-"
            f"{test_data['simulation_week'].max()}"
        )

        logger.info(
            f"Test ArticleTypes : "
            f"{test_data['articleType'].nunique():,}"
        )

        return test_data

    # ==================================================================
    # Stratified SHAP Sample
    # ==================================================================

    def create_stratified_sample(
        self,
        test_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Draw approximately 25,000 rows while preserving the
        articleType distribution of the locked test set.

        This is proportional stratification.
        """

        logger.info(
            "Creating articleType-stratified SHAP sample..."
        )

        if (
            self.shap_sample_size
            >= len(test_data)
        ):

            logger.info(
                "Requested SHAP sample is larger than test set. "
                "Using all locked-test observations."
            )

            return (
                test_data
                .copy()
                .reset_index(drop=True)
            )

        sampling_fraction = (
            self.shap_sample_size
            / len(test_data)
        )

        sampled_groups = []

        for article_type, group in (
            test_data.groupby(
                "articleType"
            )
        ):

            number_to_sample = round(
                len(group)
                * sampling_fraction
            )

            number_to_sample = max(
                1,
                number_to_sample,
            )

            number_to_sample = min(
                number_to_sample,
                len(group),
            )

            sampled_group = group.sample(
                n=number_to_sample,
                random_state=self.random_seed,
            )

            sampled_groups.append(
                sampled_group
            )

        sample = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        # Rounding can leave the sample a few rows over or under 25,000.
        # If we are over, trim back to 25,000.
        # If we are under, keep the slightly smaller sample.
        # Do not add extra rows.

        if len(sample) > self.shap_sample_size:

            sample = sample.sample(
                n=self.shap_sample_size,
                random_state=self.random_seed,
            )

        sample = sample.reset_index(
            drop=True
        )

        logger.info(
            f"SHAP sample rows  : "
            f"{len(sample):,}"
        )

        logger.info(
            f"Sample ArticleTypes: "
            f"{sample['articleType'].nunique():,}"
        )

        return sample

    # ==================================================================
    # Validate Sample Distribution
    # ==================================================================

    def save_sample_distribution(
        self,
        test_data: pd.DataFrame,
        sample: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compare the 25k SHAP sample with the full locked test.

        Two files:
        1. articleType shares (same mix of Tshirts, Jeans, ...)
        2. extra checks: weeks, Christmas share, relative_price
        """

        logger.info(
            "Validating SHAP sample distribution..."
        )

        test_counts = (
            test_data[
                "articleType"
            ]
            .value_counts()
            .rename(
                "test_rows"
            )
        )

        sample_counts = (
            sample[
                "articleType"
            ]
            .value_counts()
            .rename(
                "sample_rows"
            )
        )

        distribution = pd.concat(
            [
                test_counts,
                sample_counts,
            ],
            axis=1,
        ).fillna(0)

        distribution[
            "test_pct"
        ] = (
            distribution[
                "test_rows"
            ]
            / len(test_data)
            * 100
        )

        distribution[
            "sample_pct"
        ] = (
            distribution[
                "sample_rows"
            ]
            / len(sample)
            * 100
        )

        distribution[
            "pct_difference"
        ] = (
            distribution[
                "sample_pct"
            ]
            - distribution[
                "test_pct"
            ]
        )

        distribution = (
            distribution
            .reset_index()
            .rename(
                columns={
                    "index": (
                        "articleType"
                    )
                }
            )
        )

        output_path = (
            self.output_dir
            / "shap_sample_distribution.csv"
        )

        distribution.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "SHAP sample distribution saved to:\n"
            f"{output_path}"
        )

        # Extra QA: did we also keep a similar week / Christmas / price mix?
        qa_checks = pd.DataFrame(
            [
                {
                    "check": "mean_simulation_week",
                    "test_value": float(
                        test_data["simulation_week"].mean()
                    ),
                    "sample_value": float(
                        sample["simulation_week"].mean()
                    ),
                },
                {
                    "check": "min_simulation_week",
                    "test_value": float(
                        test_data["simulation_week"].min()
                    ),
                    "sample_value": float(
                        sample["simulation_week"].min()
                    ),
                },
                {
                    "check": "max_simulation_week",
                    "test_value": float(
                        test_data["simulation_week"].max()
                    ),
                    "sample_value": float(
                        sample["simulation_week"].max()
                    ),
                },
                {
                    "check": "christmas_share",
                    "test_value": float(
                        test_data["christmas_flag"].mean()
                    ),
                    "sample_value": float(
                        sample["christmas_flag"].mean()
                    ),
                },
                {
                    "check": "mean_relative_price",
                    "test_value": float(
                        test_data["relative_price"].mean()
                    ),
                    "sample_value": float(
                        sample["relative_price"].mean()
                    ),
                },
                {
                    "check": "median_relative_price",
                    "test_value": float(
                        test_data["relative_price"].median()
                    ),
                    "sample_value": float(
                        sample["relative_price"].median()
                    ),
                },
            ]
        )

        qa_checks["difference"] = (
            qa_checks["sample_value"]
            - qa_checks["test_value"]
        )

        qa_path = (
            self.output_dir
            / "shap_sample_qa.csv"
        )

        qa_checks.to_csv(
            qa_path,
            index=False,
        )

        logger.info(
            "SHAP sample QA checks saved to:\n"
            f"{qa_path}"
        )

        return distribution

    # ==================================================================
    # Load Final Model
    # ==================================================================

    def load_model_artifacts(
        self,
    ):
        """
        Load the final fitted preprocessor and XGBoost model.

        No retraining happens here.
        """

        logger.info(
            "Loading final XGBoost demand model..."
        )

        if not self.preprocessor_path.exists():

            raise FileNotFoundError(
                "Final preprocessor not found:\n"
                f"{self.preprocessor_path}"
            )

        if not self.model_path.exists():

            raise FileNotFoundError(
                "Final XGBoost model not found:\n"
                f"{self.model_path}"
            )

        preprocessor = joblib.load(
            self.preprocessor_path
        )

        # joblib because demand_model.py used joblib.dump,
        # not XGBoost's native .json save.

        model = joblib.load(
            self.model_path
        )

        logger.info(
            "Model artifacts loaded."
        )

        return (
            preprocessor,
            model,
        )

    # ==================================================================
    # Transform SHAP Sample
    # ==================================================================

    def transform_sample(
        self,
        sample: pd.DataFrame,
        preprocessor,
    ) -> pd.DataFrame:
        """
        Apply the already-fitted preprocessor.

        IMPORTANT:
        We use transform(), not fit_transform().
        """

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        X = sample[
            feature_columns
        ].copy()

        X_processed = (
            preprocessor.transform(
                X
            )
        )

        feature_names = (
            preprocessor
            .get_feature_names_out()
        )

        # For this feature count and 25,000 rows,
        # converting to dense should remain manageable.
        if hasattr(
            X_processed,
            "toarray",
        ):

            X_processed = (
                X_processed.toarray()
            )

        X_processed_df = pd.DataFrame(
            X_processed,
            columns=feature_names,
        )

        logger.info(
            "Processed SHAP matrix shape: "
            f"{X_processed_df.shape}"
        )

        return X_processed_df

    # ==================================================================
    # Calculate SHAP Values
    # ==================================================================

    def calculate_shap_values(
        self,
        model: XGBRegressor,
        X_processed: pd.DataFrame,
    ):
        """
        Calculate SHAP values using TreeExplainer.
        """

        logger.info(
            "Calculating SHAP values..."
        )

        explainer = shap.TreeExplainer(
            model
        )

        shap_values = explainer(
            X_processed
        )

        logger.info(
            "SHAP calculation completed."
        )

        return shap_values

    # ==================================================================
    # Encoded Feature Importance
    # ==================================================================

    def calculate_encoded_importance(
        self,
        shap_values,
        X_processed: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate mean absolute SHAP importance for every actual
        encoded XGBoost input column.
        """

        logger.info(
            "Calculating encoded-feature SHAP importance..."
        )

        mean_abs_shap = (
            np.abs(
                shap_values.values
            )
            .mean(axis=0)
        )

        encoded_importance = pd.DataFrame(
            {
                "encoded_feature": (
                    X_processed.columns
                ),
                "mean_abs_shap": (
                    mean_abs_shap
                ),
            }
        )

        encoded_importance = (
            encoded_importance
            .sort_values(
                by="mean_abs_shap",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        total_importance = (
            encoded_importance[
                "mean_abs_shap"
            ]
            .sum()
        )

        encoded_importance[
            "importance_pct"
        ] = (
            encoded_importance[
                "mean_abs_shap"
            ]
            / total_importance
            * 100
        )

        output_path = (
            self.output_dir
            / "encoded_feature_importance.csv"
        )

        encoded_importance.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Encoded feature importance saved to:\n"
            f"{output_path}"
        )

        return encoded_importance

    # ==================================================================
    # Map Encoded Columns Back to Business Features
    # ==================================================================

    @staticmethod
    def map_business_feature(
        encoded_feature: str,
    ) -> str:
        """
        Example:

            categorical__articleType_Tshirts
                    ↓
                articleType
        """

        if encoded_feature.startswith(
            "categorical__articleType_"
        ):
            return "articleType"

        if encoded_feature.startswith(
            "categorical__gender_"
        ):
            return "gender"

        if encoded_feature.startswith(
            "categorical__catalog_season_"
        ):
            return "catalog_season"

        if encoded_feature.startswith(
            "categorical__current_season_"
        ):
            return "current_season"

        if encoded_feature.endswith(
            "__base_price"
        ):
            return "base_price"

        if encoded_feature.endswith(
            "__relative_price"
        ):
            return "relative_price"

        if encoded_feature.endswith(
            "__christmas_flag"
        ):
            return "christmas_flag"

        if encoded_feature.endswith(
            "__simulation_week"
        ):
            return "simulation_week"

        return encoded_feature

    # ==================================================================
    # Business-Level Feature Importance
    # ==================================================================

    def calculate_business_importance(
        self,
        shap_values,
        X_processed: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Aggregate one-hot SHAP back to the original 8 inputs.

        For each row, add the dummy SHAPs that belong to one business
        column (example: all articleType_* columns). Then take the
        mean absolute value of that row total.
        """

        logger.info(
            "Calculating business-level SHAP importance..."
        )

        shap_matrix = shap_values.values

        business_names = [
            self.map_business_feature(column)
            for column
            in X_processed.columns
        ]

        unique_features = []

        for name in business_names:

            if name not in unique_features:

                unique_features.append(
                    name
                )

        rows = []

        for feature in unique_features:

            column_indexes = [
                index
                for index, name
                in enumerate(business_names)
                if name == feature
            ]

            # One number per row: net SHAP from this original feature.
            grouped_shap = shap_matrix[
                :,
                column_indexes,
            ].sum(axis=1)

            rows.append(
                {
                    "business_feature": feature,
                    "mean_abs_shap": float(
                        np.abs(grouped_shap).mean()
                    ),
                }
            )

        business_importance = (
            pd.DataFrame(rows)
            .sort_values(
                by="mean_abs_shap",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        total_importance = (
            business_importance[
                "mean_abs_shap"
            ]
            .sum()
        )

        business_importance[
            "importance_pct"
        ] = (
            business_importance[
                "mean_abs_shap"
            ]
            / total_importance
            * 100
        )

        output_path = (
            self.output_dir
            / "business_feature_importance.csv"
        )

        business_importance.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Business feature importance saved to:\n"
            f"{output_path}"
        )

        return business_importance

    # ==================================================================
    # Find Encoded Feature Column
    # ==================================================================

    @staticmethod
    def find_feature_column(
        X_processed: pd.DataFrame,
        suffix: str,
    ) -> str:
        """
        Find one encoded column such as:

            numeric__relative_price
        """

        matching = [
            column
            for column
            in X_processed.columns
            if column.endswith(
                suffix
            )
        ]

        if len(matching) != 1:

            raise ValueError(
                f"Could not uniquely identify feature "
                f"ending with '{suffix}'. "
                f"Matches: {matching}"
            )

        return matching[0]

    # ==================================================================
    # Relative Price SHAP Summary
    # ==================================================================

    def calculate_relative_price_summary(
        self,
        sample: pd.DataFrame,
        shap_values,
        X_processed: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Numerically inspect how relative_price contributes to demand.

        Price groups:
            below base
            approximately base
            above base
        """

        logger.info(
            "Calculating relative-price SHAP summary..."
        )

        relative_price_column = (
            self.find_feature_column(
                X_processed,
                "__relative_price",
            )
        )

        relative_price_index = (
            X_processed.columns
            .get_loc(
                relative_price_column
            )
        )

        analysis = pd.DataFrame(
            {
                "relative_price": (
                    sample[
                        "relative_price"
                    ]
                    .to_numpy()
                ),

                "relative_price_shap": (
                    shap_values.values[
                        :,
                        relative_price_index,
                    ]
                ),
            }
        )

        # --------------------------------------------------------------
        # Price groups
        # --------------------------------------------------------------
        #
        # Around base is defined as approximately +/-1%.
        #

        conditions = [
            (
                analysis[
                    "relative_price"
                ]
                < 0.99
            ),
            (
                analysis[
                    "relative_price"
                ]
                <= 1.01
            ),
        ]

        choices = [
            "Below base price",
            "Around base price",
        ]

        analysis[
            "price_group"
        ] = np.select(
            conditions,
            choices,
            default="Above base price",
        )

        summary = (
            analysis
            .groupby(
                "price_group",
                as_index=False,
            )
            .agg(
                observations=(
                    "relative_price",
                    "count",
                ),

                mean_relative_price=(
                    "relative_price",
                    "mean",
                ),

                mean_shap=(
                    "relative_price_shap",
                    "mean",
                ),

                median_shap=(
                    "relative_price_shap",
                    "median",
                ),

                mean_abs_shap=(
                    "relative_price_shap",
                    lambda x: (
                        np.abs(x).mean()
                    ),
                ),

                positive_shap_share=(
                    "relative_price_shap",
                    lambda x: (
                        (x > 0).mean()
                    ),
                ),

                negative_shap_share=(
                    "relative_price_shap",
                    lambda x: (
                        (x < 0).mean()
                    ),
                ),
            )
        )

        output_path = (
            self.output_dir
            / "relative_price_shap_summary.csv"
        )

        summary.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Relative-price SHAP summary saved to:\n"
            f"{output_path}"
        )

        return summary

    # ==================================================================
    # Christmas Counterfactual Lift
    # ==================================================================

    def calculate_christmas_counterfactual_lift(
        self,
        sample: pd.DataFrame,
        preprocessor,
        model: XGBRegressor,
    ) -> pd.DataFrame:
        """
        Estimate the Christmas effect by flipping only christmas_flag.

        Same rows, same type / season / price / week.
        Predict with flag = 0, then flag = 1.
        Lift = prediction(1) - prediction(0).

        christmas_flag stays in SHAP importance. This table replaces
        the old 0-vs-1 mean SHAP comparison, which was not a lift.
        """

        logger.info(
            "Calculating Christmas counterfactual lift..."
        )

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        # Two copies of the SHAP sample. Only the flag changes.

        sample_off = sample.copy()
        sample_on = sample.copy()

        sample_off["christmas_flag"] = 0
        sample_on["christmas_flag"] = 1

        pred_off = model.predict(
            preprocessor.transform(
                sample_off[feature_columns]
            )
        )

        pred_on = model.predict(
            preprocessor.transform(
                sample_on[feature_columns]
            )
        )

        lift = pred_on - pred_off

        row_level = pd.DataFrame(
            {
                "articleType": (
                    sample["articleType"].to_numpy()
                ),
                "pred_christmas_off": pred_off,
                "pred_christmas_on": pred_on,
                "christmas_lift": lift,
            }
        )

        by_type = (
            row_level
            .groupby(
                "articleType",
                as_index=False,
            )
            .agg(
                observations=(
                    "christmas_lift",
                    "count",
                ),
                mean_pred_off=(
                    "pred_christmas_off",
                    "mean",
                ),
                mean_pred_on=(
                    "pred_christmas_on",
                    "mean",
                ),
                mean_lift=(
                    "christmas_lift",
                    "mean",
                ),
                median_lift=(
                    "christmas_lift",
                    "median",
                ),
            )
        )

        overall = pd.DataFrame(
            [
                {
                    "articleType": "OVERALL",
                    "observations": len(row_level),
                    "mean_pred_off": float(
                        np.mean(pred_off)
                    ),
                    "mean_pred_on": float(
                        np.mean(pred_on)
                    ),
                    "mean_lift": float(
                        np.mean(lift)
                    ),
                    "median_lift": float(
                        np.median(lift)
                    ),
                }
            ]
        )

        summary = pd.concat(
            [overall, by_type],
            ignore_index=True,
        )

        type_only = (
            summary[
                summary["articleType"]
                != "OVERALL"
            ]
            .sort_values(
                by="mean_lift",
                ascending=False,
            )
        )

        summary = pd.concat(
            [
                summary[
                    summary["articleType"]
                    == "OVERALL"
                ],
                type_only,
            ],
            ignore_index=True,
        )

        output_path = (
            self.output_dir
            / "christmas_counterfactual_lift.csv"
        )

        summary.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            f"Overall Christmas lift "
            f"(flag 1 minus flag 0): "
            f"{float(np.mean(lift)):.2f}"
        )

        logger.info(
            "Christmas counterfactual lift saved to:\n"
            f"{output_path}"
        )

        return summary

    # ==================================================================
    # Local Prediction Explanation
    # ==================================================================

    def create_local_explanation(
        self,
        sample: pd.DataFrame,
        shap_values,
        X_processed: pd.DataFrame,
        model: XGBRegressor,
    ) -> pd.DataFrame:
        """
        Save the strongest SHAP contributions for one typical row.

        Prefer a Tshirts week whose predicted demand is closest to
        the Tshirts median. Tshirts is the largest type, so this is
        a common product, not the first alphabetical row.
        """

        logger.info(
            "Creating local SHAP explanation..."
        )

        predictions = model.predict(
            X_processed
        )

        tshirt_mask = (
            sample["articleType"]
            == "Tshirts"
        ).to_numpy()

        if tshirt_mask.any():

            candidate_indexes = np.flatnonzero(
                tshirt_mask
            )

        else:

            candidate_indexes = np.arange(
                len(sample)
            )

        candidate_predictions = predictions[
            candidate_indexes
        ]

        median_prediction = float(
            np.median(candidate_predictions)
        )

        row_number = int(
            candidate_indexes[
                np.argmin(
                    np.abs(
                        candidate_predictions
                        - median_prediction
                    )
                )
            ]
        )

        prediction = float(
            model.predict(
                X_processed.iloc[
                    [row_number]
                ]
            )[0]
        )

        actual_demand = float(
            sample.iloc[
                row_number
            ][
                "potential_demand"
            ]
        )

        shap_row = pd.DataFrame(
            {
                "encoded_feature": (
                    X_processed.columns
                ),

                "feature_value": (
                    X_processed.iloc[
                        row_number
                    ].to_numpy()
                ),

                "shap_value": (
                    shap_values.values[
                        row_number
                    ]
                ),
            }
        )

        shap_row[
            "business_feature"
        ] = (
            shap_row[
                "encoded_feature"
            ]
            .apply(
                self.map_business_feature
            )
        )

        shap_row[
            "abs_shap"
        ] = np.abs(
            shap_row[
                "shap_value"
            ]
        )

        shap_row = (
            shap_row
            .sort_values(
                by="abs_shap",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        # Keep top 20 contributions for easy inspection.
        local_explanation = (
            shap_row
            .head(20)
            .copy()
        )

        local_explanation[
            "product_id"
        ] = (
            sample.iloc[
                row_number
            ][
                "product_id"
            ]
        )

        local_explanation[
            "articleType"
        ] = (
            sample.iloc[
                row_number
            ][
                "articleType"
            ]
        )

        local_explanation[
            "simulation_week"
        ] = (
            sample.iloc[
                row_number
            ][
                "simulation_week"
            ]
        )

        local_explanation[
            "predicted_demand"
        ] = prediction

        local_explanation[
            "actual_potential_demand"
        ] = actual_demand

        output_path = (
            self.output_dir
            / "local_prediction_explanation.csv"
        )

        local_explanation.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            f"Local prediction product : "
            f"{sample.iloc[row_number]['product_id']}"
        )

        logger.info(
            f"ArticleType              : "
            f"{sample.iloc[row_number]['articleType']}"
        )

        logger.info(
            f"Predicted demand         : "
            f"{prediction:.2f}"
        )

        logger.info(
            f"Actual potential demand  : "
            f"{actual_demand:.2f}"
        )

        logger.info(
            "Local explanation saved to:\n"
            f"{output_path}"
        )

        return local_explanation

    # ==================================================================
    # Run SHAP Analysis
    # ==================================================================

    def run(
        self,
    ) -> None:
        """
        Execute complete non-visual SHAP analysis.
        """

        logger.info("=" * 60)
        logger.info(
            "STARTING SHAP EXPLAINABILITY ANALYSIS"
        )
        logger.info("=" * 60)

        # --------------------------------------------------------------
        # Step 1: Load synthetic data
        # --------------------------------------------------------------

        data = self.load_data()

        # --------------------------------------------------------------
        # Step 2: Recreate demand-model features
        # --------------------------------------------------------------

        data = self.prepare_features(
            data
        )

        # --------------------------------------------------------------
        # Step 3: Locked test data
        # --------------------------------------------------------------

        test_data = (
            self.get_locked_test_data(
                data
            )
        )

        # --------------------------------------------------------------
        # Step 4: Stratified 25,000-row sample
        # --------------------------------------------------------------

        sample = (
            self.create_stratified_sample(
                test_data
            )
        )

        # --------------------------------------------------------------
        # Step 5: Save sample-distribution QA
        # --------------------------------------------------------------

        distribution = (
            self.save_sample_distribution(
                test_data,
                sample,
            )
        )

        # --------------------------------------------------------------
        # Step 6: Load final model
        # --------------------------------------------------------------

        (
            preprocessor,
            model,
        ) = (
            self.load_model_artifacts()
        )

        # --------------------------------------------------------------
        # Step 7: Transform sample
        # --------------------------------------------------------------

        X_processed = (
            self.transform_sample(
                sample,
                preprocessor,
            )
        )

        # --------------------------------------------------------------
        # Step 8: SHAP values
        # --------------------------------------------------------------

        shap_values = (
            self.calculate_shap_values(
                model,
                X_processed,
            )
        )

        # --------------------------------------------------------------
        # Step 9: Encoded feature importance
        # --------------------------------------------------------------

        encoded_importance = (
            self.calculate_encoded_importance(
                shap_values,
                X_processed,
            )
        )

        # --------------------------------------------------------------
        # Step 10: Business-level importance
        # --------------------------------------------------------------

        business_importance = (
            self.calculate_business_importance(
                shap_values,
                X_processed,
            )
        )

        # --------------------------------------------------------------
        # Step 11: Relative-price analysis
        # --------------------------------------------------------------

        price_summary = (
            self.calculate_relative_price_summary(
                sample,
                shap_values,
                X_processed,
            )
        )

        # --------------------------------------------------------------
        # Step 12: Christmas counterfactual lift
        # --------------------------------------------------------------

        christmas_summary = (
            self.calculate_christmas_counterfactual_lift(
                sample,
                preprocessor,
                model,
            )
        )

        # --------------------------------------------------------------
        # Step 13: Local prediction explanation
        # --------------------------------------------------------------

        local_explanation = (
            self.create_local_explanation(
                sample,
                shap_values,
                X_processed,
                model,
            )
        )

        # --------------------------------------------------------------
        # Console summaries
        # --------------------------------------------------------------

        logger.info(
            "\nBusiness-Level SHAP Importance:\n"
            f"{business_importance.to_string(index=False)}"
        )

        logger.info(
            "\nRelative-Price SHAP Summary:\n"
            f"{price_summary.to_string(index=False)}"
        )

        logger.info(
            "\nChristmas Counterfactual Lift:\n"
            f"{christmas_summary.to_string(index=False)}"
        )

        logger.info("=" * 60)
        logger.info(
            "SHAP ANALYSIS COMPLETED SUCCESSFULLY"
        )
        logger.info("=" * 60)


if __name__ == "__main__":

    shap_analysis = SHAPAnalysis()

    shap_analysis.run()
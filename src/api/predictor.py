"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : predictor.py

Purpose
-------
Load the saved demand preprocessor and XGBoost model once, then
score product-week rows for the FastAPI service.

No retraining happens here.

===============================================================================
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config import config
from src.api.schemas import DemandFeatures
from src.utils.logger import logger


class DemandPredictor:
    """
    Inference wrapper around demand_preprocessor.pkl and
    demand_xgboost.pkl.
    """

    def __init__(self) -> None:

        self.demand_model_dir = (
            config.paths.processed_data
            / "demand_model"
        )

        self.preprocessor_path = (
            self.demand_model_dir
            / "demand_preprocessor.pkl"
        )

        self.model_path = (
            self.demand_model_dir
            / "demand_xgboost.pkl"
        )

        # Same feature order as demand_model.py.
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

        self.preprocessor = None
        self.model: XGBRegressor | None = None

    def load(self) -> None:
        """Load joblib artifacts saved by demand_model.py Part 2."""

        if not self.preprocessor_path.exists():
            raise FileNotFoundError(
                "Preprocessor not found:\n"
                f"{self.preprocessor_path}"
            )

        if not self.model_path.exists():
            raise FileNotFoundError(
                "XGBoost model not found:\n"
                f"{self.model_path}"
            )

        logger.info("Loading demand-model artifacts...")

        self.preprocessor = joblib.load(
            self.preprocessor_path
        )

        self.model = joblib.load(
            self.model_path
        )

        logger.info("Demand-model artifacts loaded.")

    @property
    def is_ready(self) -> bool:
        return (
            self.preprocessor is not None
            and self.model is not None
        )

    def features_to_frame(
        self,
        rows: list[DemandFeatures],
    ) -> pd.DataFrame:
        """Turn API rows into the training feature table."""

        records = []

        for row in rows:
            records.append(
                {
                    "articleType": row.articleType,
                    "gender": row.gender,
                    "catalog_season": row.catalog_season,
                    "current_season": row.current_season,
                    "base_price": row.base_price,
                    "relative_price": row.relative_price,
                    "christmas_flag": int(row.christmas_flag),
                    "simulation_week": row.simulation_week,
                }
            )

        return pd.DataFrame(records)

    def predict_frame(
        self,
        data: pd.DataFrame,
    ) -> np.ndarray:
        """Transform with the fitted preprocessor, then predict."""

        if not self.is_ready:
            raise RuntimeError(
                "Demand model is not loaded."
            )

        feature_columns = (
            self.categorical_features
            + self.numeric_features
        )

        X_processed = self.preprocessor.transform(
            data[feature_columns]
        )

        predictions = self.model.predict(
            X_processed
        )

        # Demand cannot be negative.
        return np.maximum(predictions, 0.0)

    def predict_rows(
        self,
        rows: list[DemandFeatures],
    ) -> list[dict]:
        data = self.features_to_frame(rows)
        predictions = self.predict_frame(data)

        results = []

        for index, row in enumerate(rows):
            results.append(
                {
                    "predicted_demand": float(
                        predictions[index]
                    ),
                    "relative_price": float(
                        row.relative_price
                    ),
                }
            )

        return results

    def christmas_lift(
        self,
        row: DemandFeatures,
    ) -> dict:
        """
        Keep every feature fixed. Score flag=0 and flag=1.
        lift = on - off
        """

        off = row.model_copy(
            update={"christmas_flag": 0}
        )

        on = row.model_copy(
            update={"christmas_flag": 1}
        )

        pred_off, pred_on = self.predict_frame(
            self.features_to_frame([off, on])
        )

        return {
            "predicted_demand_off": float(pred_off),
            "predicted_demand_on": float(pred_on),
            "christmas_lift": float(
                pred_on - pred_off
            ),
        }

    def price_scenarios(
        self,
        row: DemandFeatures,
        relative_prices: list[float] | None = None,
    ) -> dict:
        """
        Locked elasticity prices: 0.97, 1.00, 1.03.
        Context stays the same; only relative_price changes.
        """

        if relative_prices is None:
            relative_prices = [0.97, 1.00, 1.03]

        scenario_rows = [
            row.model_copy(
                update={"relative_price": price}
            )
            for price in relative_prices
        ]

        predictions = self.predict_frame(
            self.features_to_frame(scenario_rows)
        )

        scenarios = []

        for price, demand in zip(
            relative_prices,
            predictions,
        ):
            scenarios.append(
                {
                    "relative_price": price,
                    "predicted_demand": float(demand),
                }
            )

        return {"scenarios": scenarios}

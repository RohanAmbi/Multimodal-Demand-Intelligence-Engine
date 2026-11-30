"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : schemas.py

Purpose
-------
Request and response shapes for the demand inference API.

These fields match the XGBoost demand model:
articleType, gender, catalog_season, current_season,
base_price, relative_price, christmas_flag, simulation_week.

===============================================================================
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class DemandFeatures(BaseModel):
    """
    One product-week the demand model can score.
    """

    articleType: str = Field(
        examples=["Tshirts"],
    )

    gender: str = Field(
        examples=["Men"],
    )

    catalog_season: str = Field(
        examples=["Summer"],
    )

    current_season: str = Field(
        examples=["Winter"],
    )

    base_price: float = Field(
        gt=0,
        examples=[30.0],
    )

    christmas_flag: int = Field(
        ge=0,
        le=1,
        examples=[0],
    )

    simulation_week: int = Field(
        ge=1,
        le=104,
        examples=[90],
    )

    # Either relative_price or selling_price is required.
    relative_price: float | None = Field(
        default=None,
        gt=0,
        examples=[0.97],
    )

    selling_price: float | None = Field(
        default=None,
        gt=0,
        examples=[29.1],
    )

    @model_validator(mode="after")
    def resolve_relative_price(self) -> DemandFeatures:
        """
        relative_price = selling_price / base_price
        when the caller sends a dollar price instead.
        """

        if self.relative_price is not None:
            return self

        if self.selling_price is None:
            raise ValueError(
                "Provide relative_price or selling_price."
            )

        self.relative_price = (
            self.selling_price
            / self.base_price
        )

        return self


class DemandPrediction(BaseModel):
    """Predicted unconstrained weekly demand."""

    predicted_demand: float
    relative_price: float


class BatchPredictRequest(BaseModel):
    rows: list[DemandFeatures] = Field(
        min_length=1,
        max_length=1000,
    )


class BatchPredictResponse(BaseModel):
    predictions: list[DemandPrediction]


class ChristmasLiftResponse(BaseModel):
    """
    Same context, only christmas_flag changes.
    lift = prediction(flag=1) - prediction(flag=0)
    """

    predicted_demand_off: float
    predicted_demand_on: float
    christmas_lift: float


class PriceScenario(BaseModel):
    relative_price: float
    predicted_demand: float


class PriceScenarioResponse(BaseModel):
    """Locked elasticity prices: 0.97, 1.00, 1.03."""

    scenarios: list[PriceScenario]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    preprocessor_path: str
    model_path: str

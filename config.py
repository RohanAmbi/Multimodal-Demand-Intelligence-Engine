"""
================================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : config.py

Author  : Rohan Ambokar
Version : 1.0.0

================================================================================

Purpose
-------
This file acts as the central configuration hub for the entire project.

Instead of scattering values such as file paths, model names, image sizes,
training parameters, or simulation settings throughout the codebase, every
configurable value is defined here.

Benefits
--------
Easy to modify project settings
No hard-coded ("magic") values
Cleaner and more maintainable source code
Better reproducibility
Single source of truth

Every module should import the global `config` object defined at the end of
this file instead of defining its own constants.

Example
-------
from config import config

raw_data_path = config.paths.raw_data
batch_size = config.dataset.batch_size

================================================================================
"""

from __future__ import annotations

# Beginner note:
# This file does not run the ML pipeline by itself. It only stores settings.
# Other files import `config` from here and reuse the same paths, model names,
# dataset names, and training parameters.

from dataclasses import dataclass, field
from pathlib import Path


# =============================================================================
# Project Configuration
# =============================================================================

@dataclass(frozen=True)
class ProjectConfig:
    """
    Stores high-level project settings.

    These settings are used throughout the project and generally remain
    unchanged unless the project itself changes.
    """

    # -------------------------------------------------------------------------
    # Human-readable project information
    # -------------------------------------------------------------------------

    # Basic information about the project.
    project_name: str = "Multimodal Retail Demand Intelligence Platform"

    version: str = "1.0.0"

    author: str = "Rohan Ambokar"

    # -------------------------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------------------------
    #
    # Machine Learning experiments often involve randomness.
    #
    # Examples:
    # - Random train/test splitting
    # - Random Forest sampling
    # - XGBoost initialization
    # - Synthetic demand generation
    #
    # Using a fixed random seed ensures that the project produces the
    # same results every time it is executed.
    #
    # A fixed seed makes random operations repeatable.
    random_seed: int = 42

    # -------------------------------------------------------------------------
    # CPU Configuration
    # -------------------------------------------------------------------------
    #
    # Number of CPU cores to use.
    #
    # -1 tells Scikit-Learn (and other libraries) to use every
    # available CPU core.
    #
    # -1 usually means "use all available CPU cores".
    num_workers: int = -1


# =============================================================================
# Path Configuration
# =============================================================================

@dataclass(frozen=True)
class PathConfig:
    """
    Stores every folder used by the project.

    Why use pathlib.Path instead of strings?

    Path objects automatically work across Windows, macOS and Linux,
    making the project operating-system independent.

    Example
    -------
    Instead of:

        "data/raw/images"

    we can simply write:

        config.paths.raw_data
    """

    # -------------------------------------------------------------------------
    # Project Root Directory
    # -------------------------------------------------------------------------
    #
    # __file__ refers to the location of config.py.
    #
    # Since config.py lives in the project root,
    # this automatically finds the root directory regardless
    # of where the project is cloned.
    #
    # This automatically points to the folder where config.py is stored.
    project_root: Path = Path(__file__).resolve().parent

    # -------------------------------------------------------------------------
    # Data Directories
    # -------------------------------------------------------------------------

    data: Path = field(init=False)

    raw_data: Path = field(init=False)

    processed_data: Path = field(init=False)

    synthetic_data: Path = field(init=False)

    embeddings: Path = field(init=False)

    interim: Path = field(init=False)

    # -------------------------------------------------------------------------
    # Model Directory
    # -------------------------------------------------------------------------

    models: Path = field(init=False)

    # -------------------------------------------------------------------------
    # Report Directories
    # -------------------------------------------------------------------------

    reports: Path = field(init=False)

    figures: Path = field(init=False)

    metrics: Path = field(init=False)

    validation_reports: Path = field(init=False)

    # -------------------------------------------------------------------------
    # Logs
    # -------------------------------------------------------------------------

    logs: Path = field(init=False)

    # -------------------------------------------------------------------------
    # MLflow
    # -------------------------------------------------------------------------

    mlruns: Path = field(init=False)

    def __post_init__(self) -> None:
        """
        Automatically construct every folder from the project root.

        Why use __post_init__?

        Some paths depend on other paths.

        For example:

        raw_data depends on data

        Instead of manually writing the complete folder path every
        time, we construct them once here.
        """

        # Because this dataclass is frozen, attributes cannot normally
        # be modified after initialization.
        #
        # object.__setattr__ is the officially recommended way to
        # initialize derived attributes inside frozen dataclasses.
        # All derived paths are built from the project root.
        # Example: project_root / "data" becomes the complete data folder path.
        object.__setattr__(self, "data", self.project_root / "data")

        object.__setattr__(self, "raw_data", self.data / "raw")

        object.__setattr__(self, "processed_data", self.data / "processed")

        object.__setattr__(self, "synthetic_data", self.data / "synthetic")

        object.__setattr__(self, "embeddings", self.data / "embeddings")

        object.__setattr__(self, "interim", self.data / "interim")

        object.__setattr__(self, "models", self.project_root / "models")

        object.__setattr__(self, "reports", self.project_root / "reports")

        object.__setattr__(self, "figures", self.reports / "figures")

        object.__setattr__(self, "metrics", self.reports / "metrics")

        object.__setattr__(
            self,
            "validation_reports",
            self.reports / "validation",
        )

        object.__setattr__(self, "logs", self.project_root / "logs")

        object.__setattr__(self, "mlruns", self.project_root / "mlruns")
        
# =============================================================================
# Logging Configuration
# =============================================================================

@dataclass(frozen=True)
class LoggingConfig:
    """
    Stores all logging-related settings.

    Logging records what happens while the project is running.

    Instead of printing messages to the console, professional applications
    write structured log messages to a log file.

    Example
    -------
    2026-07-25 14:32:18 | INFO | Dataset loaded successfully.

    Logging makes debugging much easier because we can trace exactly what
    happened before an error occurred.
    """

    # Log file name
    # Log messages will be saved inside logs/project.log.
    log_file: str = "project.log"

    # Logging level.
    #
    # Typical levels:
    #
    # DEBUG    -> Detailed developer information
    # INFO     -> Normal execution messages
    # WARNING  -> Something unexpected happened
    # ERROR    -> Operation failed
    # CRITICAL -> Program cannot continue
    #
    log_level: str = "INFO"

    # Standard log message format.
    #
    # %(asctime)s  -> Date & Time
    # %(levelname)s -> INFO / ERROR etc.
    # %(message)s -> Actual log message
    #
    log_format: str = (
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    # Date format used in log files.
    date_format: str = "%Y-%m-%d %H:%M:%S"

    # Save logs to file.
    save_to_file: bool = True

    # Also display logs in terminal.
    console_output: bool = True


# =============================================================================
# Dataset Configuration
# =============================================================================

@dataclass(frozen=True)
class DatasetConfig:
    """
    Stores information related to the fashion dataset.

    Every module that works with the dataset should obtain the required
    settings from this configuration instead of hard-coding values.
    """

    # -------------------------------------------------------------------------
    # Dataset Information
    # -------------------------------------------------------------------------

    dataset_name: str = "Fashion Product Images Dataset"
    kaggle_dataset: str = "paramaggarwal/fashion-product-images-small"
    download_if_missing: bool = True
    delete_zip_after_extract: bool = True

    raw_metadata_file: str = "styles.csv"
    metadata_file: str = "filtered_styles.csv"
    minimum_article_type_frequency: int = 500

    image_folder: str = "images"

    # -------------------------------------------------------------------------
    # Image Processing
    # -------------------------------------------------------------------------
    #
    # Images will be resized before being passed into ResNet50.
    #
    # ResNet50 expects images of size 224 Ã— 224.
    #
    # Most pretrained image models expect a fixed input size.
    image_size: tuple[int, int] = (224, 224)

    # Number of color channels.
    #
    # RGB = 3
    #
    image_channels: int = 3

    # -------------------------------------------------------------------------
    # Supported Image Formats
    # -------------------------------------------------------------------------

    valid_extensions: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
    )

    # -------------------------------------------------------------------------
    # Data Validation
    # -------------------------------------------------------------------------

    minimum_image_width: int = 100

    minimum_image_height: int = 100

    allow_corrupt_images: bool = False


# =============================================================================
# Metadata Recovery Configuration
# =============================================================================

@dataclass(frozen=True)
class MetadataRecoveryConfig:
    """
    Configuration used during the metadata recovery stage.

    This stage combines computer vision and natural language processing
    to recover missing product metadata.

    Pipeline
    --------
    Product Image
        
    ResNet50
          
    Image Embedding
          
    Product Description
           
    Sentence Transformer
      
    Text Embedding
        
    Feature Fusion
        
    XGBoost Model
       
    Recovered Metadata
    """

    # -------------------------------------------------------------------------
    # Computer Vision Model
    # -------------------------------------------------------------------------

    image_encoder: str = "resnet50"

    pretrained_weights: bool = True

    # Dimension of the embedding generated by ResNet50.
    image_embedding_size: int = 2048

    # -------------------------------------------------------------------------
    # NLP Model
    # -------------------------------------------------------------------------

    sentence_transformer: str = (
        "all-MiniLM-L6-v2"
    )

    # Dimension of sentence embeddings.
    text_embedding_size: int = 384

    # -------------------------------------------------------------------------
    # Batch Processing
    # -------------------------------------------------------------------------

    batch_size: int = 32

    # -------------------------------------------------------------------------
    # Metadata Masking
    # -------------------------------------------------------------------------
    #
    # During evaluation we intentionally hide a percentage of metadata
    # to measure how accurately the model can recover it.
    #
    masking_percentage: float = 0.30

    # -------------------------------------------------------------------------
    # Feature Fusion
    # -------------------------------------------------------------------------

    normalize_embeddings: bool = True

    # -------------------------------------------------------------------------
    # Recovery Model
    # -------------------------------------------------------------------------

    recovery_model: str = "XGBoost"

    random_state: int = 42

    test_size: float = 0.20

    validation_size: float = 0.20
    
# =============================================================================
# Synthetic Demand Simulation Configuration
# =============================================================================

@dataclass(frozen=True)
class SimulationConfig:
    """
    Configuration for generating synthetic retail transactions.

    Since the Fashion Product Images Dataset does not contain sales data,
    we simulate realistic customer demand based on product attributes,
    seasonality, promotions, inventory levels, and random variations.
    """

    # Number of weeks to simulate
    simulation_weeks: int = 104

    # How many catalog products to keep (proportional by articleType).
    # 3,000 × 104 weeks ≈ 312,000 product-week rows.
    simulation_product_count: int = 3000

    # Initial inventory assigned to every product
    initial_inventory: int = 500

    # Inventory reorder threshold
    reorder_level: int = 100

    # Inventory replenishment quantity
    reorder_quantity: int = 400

    # Lead time (days) before replenishment arrives
    lead_time_days: int = 7

    # Promotion Settings
    promotion_probability: float = 0.15

    promotion_discount: float = 0.20

    # Floor / ceiling for weekly discount percentages.
    # Promotion weeks use promotion_discount, capped by maximum_discount.
    # Non-promotion weeks draw a smaller routine discount in this range.
    minimum_discount: float = 0.00

    maximum_discount: float = 0.20

    # Holiday/Festival demand multiplier
    holiday_multiplier: float = 1.50

    # Weekend demand multiplier
    weekend_multiplier: float = 1.15

    # Random demand variation
    demand_noise: float = 0.10

    # Random seed for reproducibility
    # A fixed seed makes random operations repeatable.
    random_seed: int = 42


# =============================================================================
# Feature Engineering Configuration
# =============================================================================

@dataclass(frozen=True)
class FeatureConfig:
    """
    Configuration used while creating machine learning features.
    """

    # This is the column the demand forecasting models will try to predict.
    target_column: str = "weekly_sales"

    lag_features: tuple[int, ...] = (
        1,
        2,
        4,
        8,
    )

    rolling_windows: tuple[int, ...] = (
        4,
        8,
        12,
    )

    categorical_features: tuple[str, ...] = (
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "usage",
    )

    numerical_features: tuple[str, ...] = (
        "price",
        "inventory",
        "discount",
    )


# =============================================================================
# Model Training Configuration
# =============================================================================

@dataclass(frozen=True)
class TrainingConfig:
    """
    Stores configuration used during model training.
    """

    # Dataset split ratios used during model training.
    train_ratio: float = 0.70

    validation_ratio: float = 0.15

    test_ratio: float = 0.15

    cross_validation_folds: int = 5

    scoring_metric: str = "neg_root_mean_squared_error"

    # Models that will be trained
    models: tuple[str, ...] = (
        "Linear Regression",
        "Random Forest",
        "XGBoost",
        "LightGBM",
    )

    # Random Forest
    rf_estimators: int = 300

    rf_max_depth: int = 15

    # XGBoost
    xgb_estimators: int = 300

    xgb_learning_rate: float = 0.05

    xgb_max_depth: int = 8

    # LightGBM
    lgb_estimators: int = 300

    lgb_learning_rate: float = 0.05

    lgb_max_depth: int = 8

    # A fixed seed makes random operations repeatable.
    random_seed: int = 42


# =============================================================================
# MLflow Configuration
# =============================================================================

@dataclass(frozen=True)
class MLflowConfig:
    """
    Configuration for experiment tracking using MLflow.
    """

    experiment_name: str = "Retail Demand Forecasting"

    tracking_uri: str = "mlruns"

    log_models: bool = True

    log_artifacts: bool = True

    log_metrics: bool = True

    log_parameters: bool = True


# =============================================================================
# Dashboard Configuration
# =============================================================================

@dataclass(frozen=True)
class DashboardConfig:
    """
    Configuration for the Streamlit dashboard.
    """

    title: str = "Retail Demand Intelligence Dashboard"

    host: str = "localhost"

    port: int = 8501

    refresh_interval: int = 60


# =============================================================================
# Master Configuration
# =============================================================================

@dataclass(frozen=True)
class Config:
    """
    Master configuration object.

    Instead of creating every configuration separately throughout the
    project, we create one master object.

    Example
    -------
    config.training.train_ratio

    config.paths.raw_data

    config.dataset.image_size
    """

    project: ProjectConfig = field(default_factory=ProjectConfig)

    paths: PathConfig = field(default_factory=PathConfig)

    logging: LoggingConfig = field(default_factory=LoggingConfig)

    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    metadata: MetadataRecoveryConfig = field(
        default_factory=MetadataRecoveryConfig
    )

    simulation: SimulationConfig = field(
        default_factory=SimulationConfig
    )

    features: FeatureConfig = field(
        default_factory=FeatureConfig
    )

    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )

    mlflow: MLflowConfig = field(
        default_factory=MLflowConfig
    )

    dashboard: DashboardConfig = field(
        default_factory=DashboardConfig
    )


# =============================================================================
# Global Configuration Object
# =============================================================================

#
# This object will be imported throughout the project.
#
# Example
#
# from config import config
#
# image_size = config.dataset.image_size
# train_ratio = config.training.train_ratio
# raw_data_path = config.paths.raw_data
#

# This single object is imported by the rest of the project.
# Example:
#     from config import config
#     print(config.paths.raw_data)
config = Config()


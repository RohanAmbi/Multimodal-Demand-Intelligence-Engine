"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : main.py

Purpose
-------
One entry point for the whole pipeline. Every stage is still runnable on its
own (python -m src....); this file only runs them in the right order.

Usage
-----
    python main.py --list                       show the stages
    python main.py                              run every stage
    python main.py --from simulate              run simulate and everything after it
    python main.py --stages demand elasticity   run only these stages

Stages that need the Kaggle images (download .. fusion) take hours on a laptop
CPU; the demand stages (simulate .. shap) take a few minutes.
===============================================================================
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from typing import Callable


def module(name: str) -> Callable[[], None]:
    """Run a pipeline module exactly as `python -m name` would."""
    return lambda: runpy.run_module(name, run_name="__main__", alter_sys=True)


def setup_project() -> None:
    from setup import ProjectSetup
    ProjectSetup().run()


def article_type_recovery() -> None:
    from src.metadata_recovery.recovery_model import ArticleTypeRecovery
    recovery = ArticleTypeRecovery()
    recovery.run()                    # Part 1: align embeddings, hold out 100 masked products
    recovery.run_model_development()  # Part 2: tune + train XGBoost, score the locked test set
    recovery.run_masked_recovery()    # Part 3: recover articleType for the 100 masked products


STAGES: list[tuple[str, str, Callable[[], None]]] = [
    ("setup", "create folders, check the project layout", setup_project),
    ("download", "download Fashion Product Images from Kaggle", module("src.data.download_dataset")),
    ("validate", "validate images and styles.csv", module("src.data.dataset_validator")),
    ("prepare", "filter the catalog to frequent articleTypes", module("src.metadata_recovery.prepare_metadata")),
    ("text", "MiniLM text embeddings (384-d)", module("src.metadata_recovery.text_encoder")),
    ("image", "ResNet50 image embeddings (2048-d)", module("src.metadata_recovery.image_encoder")),
    ("fusion", "fuse image + text into 2432-d vectors", module("src.metadata_recovery.feature_fusion")),
    ("recovery", "articleType recovery (XGBoost)", article_type_recovery),
    ("attributes", "baseColour + usage recovery by modality", module("src.metadata_recovery.attribute_recovery")),
    ("simulate", "synthetic retail panel, 3,000 products x 104 weeks", module("src.simulation.retail_simulator")),
    ("demand", "XGBoost demand model (time-based CV + locked test)", module("src.demand.demand_model")),
    ("elasticity", "counterfactual price elasticity vs hidden truth", module("src.elasticity.elasticity_recovery")),
    ("shap", "SHAP explanations", module("src.explainability.shap_analysis")),
]
NAMES = [name for name, _, _ in STAGES]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the retail demand intelligence pipeline.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stages", nargs="+", choices=NAMES, help="run only these stages (in pipeline order)")
    group.add_argument("--from", dest="start", choices=NAMES, help="run this stage and every later one")
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    return parser.parse_args(argv)


def selected(args: argparse.Namespace) -> list[str]:
    if args.stages:
        return [name for name in NAMES if name in args.stages]
    if args.start:
        return NAMES[NAMES.index(args.start):]
    return NAMES


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        for name, description, _ in STAGES:
            print(f"  {name:<11} {description}")
        return 0

    from src.utils.logger import logger

    for name, description, run in STAGES:
        if name not in selected(args):
            continue
        logger.info("=" * 70)
        logger.info("STAGE %s: %s", name, description)
        logger.info("=" * 70)
        started = time.time()
        run()
        logger.info("Stage %s finished in %.0f s", name, time.time() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())

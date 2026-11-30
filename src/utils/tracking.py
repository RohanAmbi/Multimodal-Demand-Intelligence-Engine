"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : src/utils/tracking.py

Purpose
-------
Thin MLflow wrapper used by the training scripts.

    with tracked_run("demand-xgboost", experiment="Demand Model") as run:
        run.log_params({...})
        run.log_metrics({...})
        run.log_artifact(path)

Run metadata goes to a local SQLite database (./mlflow.db) and run files to
./mlruns (config.paths.mlruns). MLflow 3 no longer accepts a plain folder as
the tracking store. Browse the runs with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Tracking is optional: if MLflow is not installed, MLFLOW_DISABLE=1 is set, or
the store cannot be opened, the same calls become no-ops (with a warning), so
training never fails because of tracking.
===============================================================================
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config import config
from src.utils.logger import logger


class _NoOpRun:
    active = False

    def log_params(self, params: dict) -> None: ...
    def log_metrics(self, metrics: dict) -> None: ...
    def log_artifact(self, path: Path | str) -> None: ...


class _MlflowRun:
    active = True

    def __init__(self, mlflow) -> None:
        self._mlflow = mlflow

    def log_params(self, params: dict) -> None:
        self._mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict) -> None:
        self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    def log_artifact(self, path: Path | str) -> None:
        if Path(path).exists():
            self._mlflow.log_artifact(str(path))


def _mlflow_or_none():
    if os.getenv("MLFLOW_DISABLE") == "1":
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


TRACKING_DB = config.paths.project_root / "mlflow.db"


def _set_experiment(mlflow, name: str) -> None:
    """Point MLflow at ./mlflow.db and create the experiment with its files under ./mlruns."""
    mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = config.paths.mlruns / name.lower().replace(" ", "_")
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=artifacts.resolve().as_uri())
    mlflow.set_experiment(name)


@contextmanager
def tracked_run(run_name: str, experiment: str | None = None, tags: dict | None = None) -> Iterator[_NoOpRun | _MlflowRun]:
    mlflow = _mlflow_or_none()
    active = None
    if mlflow is not None:
        try:
            _set_experiment(mlflow, experiment or config.mlflow.experiment_name)
            active = mlflow.start_run(run_name=run_name, tags=tags or {})
        except Exception as error:  # tracking must never stop training
            logger.warning("MLflow tracking disabled for %s: %s", run_name, error)
            active = None
    if active is None:
        yield _NoOpRun()
        return
    with active:
        logger.info("MLflow run %s (%s)", active.info.run_id, run_name)
        yield _MlflowRun(mlflow)

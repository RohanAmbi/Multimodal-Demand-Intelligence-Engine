"""main.py stage selection, MLflow wrapper fallbacks, and the published result files."""

import json

import pytest

import main
from config import config
from src.utils import tracking


def test_from_runs_the_stage_and_everything_after_it():
    assert main.selected(main.parse_args(["--from", "demand"])) == ["demand", "elasticity", "shap"]


def test_stages_run_in_pipeline_order_whatever_the_argument_order():
    assert main.selected(main.parse_args(["--stages", "shap", "simulate"])) == ["simulate", "shap"]


def test_default_runs_every_stage():
    assert main.selected(main.parse_args([])) == main.NAMES


def test_unknown_stage_is_rejected():
    with pytest.raises(SystemExit):
        main.parse_args(["--stages", "deploy"])


def test_tracking_is_a_no_op_when_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE", "1")
    with tracking.tracked_run("test") as run:
        run.log_params({"a": 1})
        run.log_metrics({"m": 1.0})
        assert run.active is False


def test_tracking_failure_never_stops_training(monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_DISABLE", raising=False)

    def broken(*_args, **_kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(tracking, "_set_experiment", broken)
    with tracking.tracked_run("test") as run:
        assert run.active is False


def test_published_demand_metrics_are_consistent():
    metrics = json.loads((config.paths.processed_data / "demand_model" / "xgboost_split_metrics.json").read_text())
    assert set(metrics) == {"train", "validate_cv", "test"}
    assert 0.7 < metrics["test"]["r2"] < 0.9  # locked test, weeks 86-104
    assert metrics["test"]["mae"] < metrics["validate_cv"]["mae"] * 1.2

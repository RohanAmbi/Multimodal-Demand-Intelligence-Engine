"""Colour / usage recovery: rare-class merging, modality slices, and the fit/evaluate path on toy data."""

import numpy as np
import pandas as pd

from src.metadata_recovery.attribute_recovery import (
    MIN_CLASS_COUNT,
    MODALITIES,
    AttributeRecovery,
    merge_rare_classes,
)


def test_rare_classes_become_other():
    labels = pd.Series(["Black"] * MIN_CLASS_COUNT + ["Teal"] * 3 + ["Rust"] * 2)
    merged = merge_rare_classes(labels)
    assert set(merged) == {"Black", "Other"}
    assert (merged == "Other").sum() == 5


def test_modalities_split_the_fused_vector_into_image_and_text():
    assert MODALITIES["image"].stop - MODALITIES["image"].start == 2048
    assert MODALITIES["text"].stop - MODALITIES["text"].start == 384
    assert MODALITIES["image"].stop == MODALITIES["text"].start
    assert MODALITIES["fused"] == slice(0, 2432)


def test_fit_and_evaluate_learn_a_separable_problem():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 200)
    X = rng.normal(size=(600, 40)).astype(np.float32)
    X[:, 0] += y * 4.0  # class signal in one column
    recovery = AttributeRecovery()
    pca, model, split = recovery.fit_one(X, y, n_classes=3)
    result = recovery.evaluate("toy", "fused", model, split, n_classes=3, seconds=0.0)
    assert pca.n_components_ <= 40
    assert result.n_test == 90 and result.n_train == 510  # 15% locked test
    assert result.accuracy > 0.9
    assert result.majority_baseline_accuracy < 0.5

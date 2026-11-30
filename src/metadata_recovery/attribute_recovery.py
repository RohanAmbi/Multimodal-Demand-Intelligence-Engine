"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : src/metadata_recovery/attribute_recovery.py

Purpose
-------
Recover two more catalog attributes from the multimodal product vectors:

    baseColour   (e.g. Black, Navy Blue, Maroon)
    usage        (Casual, Sports, Formal, Ethnic, ...)

articleType recovery lives in recovery_model.py. This module reuses the same
development set (34,614 products; the 100 masked demo products are excluded)
and answers a second question the brief raised: which modality carries the
information? Every attribute is trained three times:

    image only   ResNet50 dims   0..2047
    text only    MiniLM dims  2048..2431
    fused        all 2,432 dims

Method (per attribute, per modality)
------------------------------------
1. Rare classes (< MIN_CLASS_COUNT products) are merged into "Other", so every
   class has enough examples to learn and to evaluate.
2. Stratified 85% train / 15% locked test split (seed 42). The test rows are
   used once, at the end.
3. PCA to 128 components, fitted on the training rows only. Brief section 6
   asked whether all 2,432 dimensions are needed; PCA keeps XGBoost fast on a
   4-thread laptop and avoids fitting trees on thousands of correlated dims.
4. XGBoost multiclass with early stopping on a validation slice of the
   training rows (never the test rows).
5. Locked-test accuracy and macro F1, next to a majority-class baseline, so a
   high accuracy on an imbalanced label (usage is ~78% Casual) is not mistaken
   for skill.

Outputs (data/processed/recovery/attributes/)
---------------------------------------------
    attribute_recovery_metrics.csv     one row per attribute x modality
    <attr>_classification_report.csv   per-class precision/recall/F1 (fused)
    <attr>_fused_model.json            XGBoost model (fused)
    <attr>_fused_pca.pkl, <attr>_label_encoder.pkl
    masked_recovered_attributes.csv    colour + usage for the 100 masked products

Run
---
    python -m src.metadata_recovery.attribute_recovery
===============================================================================
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from config import config
from src.utils.logger import logger
from src.utils.tracking import tracked_run

ATTRIBUTES = ("baseColour", "usage")
MIN_CLASS_COUNT = 100
PCA_COMPONENTS = 128
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.10

# Slices of the fused 2,432-dim vector (feature_fusion.py concatenates image then text).
MODALITIES: dict[str, slice] = {
    "image": slice(0, 2048),
    "text": slice(2048, 2432),
    "fused": slice(0, 2432),
}

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    early_stopping_rounds=25,
    n_jobs=2,  # same choice as recovery_model.py: keeps an i3 / 8 GB laptop responsive
)


@dataclass
class RecoveryResult:
    attribute: str
    modality: str
    n_classes: int
    n_train: int
    n_test: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    majority_baseline_accuracy: float
    best_iteration: int
    seconds: float


def merge_rare_classes(labels: pd.Series, min_count: int = MIN_CLASS_COUNT) -> pd.Series:
    """Map classes with fewer than min_count products to 'Other'."""
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), "Other")


class AttributeRecovery:
    def __init__(self, attributes: tuple[str, ...] = ATTRIBUTES) -> None:
        self.attributes = attributes
        self.seed = config.project.random_seed
        self.recovery_dir = config.paths.processed_data / "recovery"
        self.output_dir = self.recovery_dir / "attributes"

    # ------------------------------------------------------------------ data
    def load_development_set(self) -> tuple[np.ndarray, pd.DataFrame]:
        data = np.load(self.recovery_dir / "development_embeddings.npz", allow_pickle=True)
        ids, embeddings = data["product_ids"].astype(int), data["embeddings"].astype(np.float32)
        styles = pd.read_csv(config.paths.processed_data / config.dataset.metadata_file)
        meta = pd.DataFrame({"id": ids}).merge(styles[["id", *self.attributes]], on="id", how="left")
        if len(meta) != len(ids):
            raise ValueError("duplicate product ids while joining attributes")
        logger.info("Development set: %s products x %s dims", f"{len(ids):,}", embeddings.shape[1])
        return embeddings, meta

    def labels_for(self, meta: pd.DataFrame, attribute: str) -> tuple[np.ndarray, pd.Series]:
        """Rows with a known label, and the label after merging rare classes."""
        known = meta[attribute].notna().to_numpy()
        labels = merge_rare_classes(meta.loc[known, attribute].astype(str))
        return known, labels

    # ------------------------------------------------------------------ model
    def fit_one(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[PCA, XGBClassifier, dict]:
        """Split, reduce, fit with early stopping. Returns fitted PCA, model and test arrays."""
        X_dev, X_test, y_dev, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=self.seed, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_dev, y_dev, test_size=VALIDATION_SIZE, random_state=self.seed, stratify=y_dev)

        pca = PCA(n_components=min(PCA_COMPONENTS, X.shape[1]), random_state=self.seed)
        Z_train = pca.fit_transform(X_train)  # fitted on training rows only
        Z_val, Z_test = pca.transform(X_val), pca.transform(X_test)

        model = XGBClassifier(**XGB_PARAMS, num_class=n_classes, random_state=self.seed)
        model.fit(Z_train, y_train, eval_set=[(Z_val, y_val)], verbose=False)
        split = dict(X_test=Z_test, y_test=y_test, y_train=y_train, n_train=len(y_train) + len(y_val))
        return pca, model, split

    def evaluate(self, attribute: str, modality: str, model: XGBClassifier, split: dict,
                 n_classes: int, seconds: float) -> RecoveryResult:
        y_test, y_pred = split["y_test"], model.predict(split["X_test"])
        majority = np.bincount(split["y_train"]).argmax()
        return RecoveryResult(
            attribute=attribute, modality=modality, n_classes=n_classes,
            n_train=split["n_train"], n_test=len(y_test),
            accuracy=accuracy_score(y_test, y_pred),
            macro_f1=f1_score(y_test, y_pred, average="macro"),
            weighted_f1=f1_score(y_test, y_pred, average="weighted"),
            majority_baseline_accuracy=float(np.mean(y_test == majority)),
            best_iteration=int(model.best_iteration), seconds=round(seconds, 1),
        )

    # ------------------------------------------------------------------ run
    def run(self) -> pd.DataFrame:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        embeddings, meta = self.load_development_set()
        results: list[RecoveryResult] = []

        for attribute in self.attributes:
            known, labels = self.labels_for(meta, attribute)
            encoder = LabelEncoder().fit(labels)
            y = encoder.transform(labels)
            n_classes = len(encoder.classes_)
            logger.info("%s: %s labelled products, %d classes (rare -> Other)",
                        attribute, f"{known.sum():,}", n_classes)

            for modality, cols in MODALITIES.items():
                with tracked_run(f"recovery-{attribute}-{modality}", experiment="Metadata Recovery",
                                 tags={"attribute": attribute, "modality": modality}) as run:
                    t0 = time.time()
                    pca, model, split = self.fit_one(embeddings[known][:, cols], y, n_classes)
                    res = self.evaluate(attribute, modality, model, split, n_classes, time.time() - t0)
                    results.append(res)
                    logger.info("  %-5s acc %.4f  macro F1 %.4f  (majority baseline %.4f, %ss)",
                                modality, res.accuracy, res.macro_f1, res.majority_baseline_accuracy, res.seconds)
                    run.log_params({**{k: v for k, v in XGB_PARAMS.items() if k != "n_jobs"},
                                    "pca_components": pca.n_components_, "min_class_count": MIN_CLASS_COUNT,
                                    "n_classes": n_classes, "input_dims": cols.stop - cols.start})
                    run.log_metrics({"test_accuracy": res.accuracy, "test_macro_f1": res.macro_f1,
                                     "test_weighted_f1": res.weighted_f1,
                                     "majority_baseline_accuracy": res.majority_baseline_accuracy,
                                     "best_iteration": res.best_iteration})

                    if modality == "fused":
                        self.save_fused(attribute, pca, model, encoder, split)
                        run.log_artifact(self.output_dir / f"{attribute}_classification_report.csv")

        table = pd.DataFrame([r.__dict__ for r in results])
        table.to_csv(self.output_dir / "attribute_recovery_metrics.csv", index=False)
        self.recover_masked_products()
        logger.info("Attribute recovery complete:\n%s", table[
            ["attribute", "modality", "accuracy", "macro_f1", "majority_baseline_accuracy"]].to_string(index=False))
        return table

    def save_fused(self, attribute: str, pca: PCA, model: XGBClassifier, encoder: LabelEncoder, split: dict) -> None:
        y_pred = model.predict(split["X_test"])
        report = classification_report(split["y_test"], y_pred, target_names=encoder.classes_,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(self.output_dir / f"{attribute}_classification_report.csv")
        model.save_model(self.output_dir / f"{attribute}_fused_model.json")
        joblib.dump(pca, self.output_dir / f"{attribute}_fused_pca.pkl")
        joblib.dump(encoder, self.output_dir / f"{attribute}_label_encoder.pkl")

    # ------------------------------------------------------------------ masked demo
    def load_fused(self, attribute: str) -> tuple[PCA, XGBClassifier, LabelEncoder]:
        model = XGBClassifier()
        model.load_model(self.output_dir / f"{attribute}_fused_model.json")
        return (joblib.load(self.output_dir / f"{attribute}_fused_pca.pkl"), model,
                joblib.load(self.output_dir / f"{attribute}_label_encoder.pkl"))

    def recover_masked_products(self) -> pd.DataFrame:
        """Fill colour and usage for the 100 masked demo products and score against the hidden truth."""
        data = np.load(self.recovery_dir / "masked_embeddings.npz", allow_pickle=True)
        ids, X = data["product_ids"].astype(int), data["embeddings"].astype(np.float32)
        styles = pd.read_csv(config.paths.processed_data / config.dataset.metadata_file).set_index("id")
        out = pd.DataFrame({"id": ids})
        for attribute in self.attributes:
            pca, model, encoder = self.load_fused(attribute)
            proba = model.predict_proba(pca.transform(X))
            out[f"predicted_{attribute}"] = encoder.inverse_transform(proba.argmax(axis=1))
            out[f"{attribute}_confidence"] = proba.max(axis=1).round(4)
            truth = styles[attribute].reindex(ids)
            truth = truth.where(truth.isna() | truth.isin(encoder.classes_), "Other")  # same rare-class rule as training
            out[f"true_{attribute}"] = truth.to_numpy()
            out[f"{attribute}_correct"] = out[f"predicted_{attribute}"] == out[f"true_{attribute}"]
            known = out[f"true_{attribute}"].notna()
            logger.info("Masked products, %s: %d/%d correct", attribute,
                        int(out.loc[known, f"{attribute}_correct"].sum()), int(known.sum()))
        out.to_csv(self.output_dir / "masked_recovered_attributes.csv", index=False)
        return out


def main() -> None:
    AttributeRecovery().run()


if __name__ == "__main__":
    main()

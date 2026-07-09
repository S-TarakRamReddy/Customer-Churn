"""
train_model.py — End-to-end training pipeline for the Telco Churn classifier.

Usage:
    python train_model.py

Artifacts produced:
    model/scaler.pkl         — Fitted ColumnTransformer (scaler + encoder)
    model/trained_model.pkl  — Trained RandomForestClassifier
"""

from __future__ import annotations

import os
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/dataset.csv")
MODEL_DIR = Path("model")
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ---------------------------------------------------------------------------
# Data loading & cleaning
# ---------------------------------------------------------------------------

def load_data(filepath: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load dataset and perform cleaning steps.

    Steps:
        1. Convert 'TotalCharges' to float (blank strings → NaN).
        2. Drop 11 rows where 'TotalCharges' is NaN (< 0.2% of data).
        3. Remove 'customerID' — carries no predictive signal.
        4. Map target 'Churn' to binary integer {0, 1}.

    Args:
        filepath: Path to the raw CSV file.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    log.info("Loading data from '%s' …", filepath)
    df = pd.read_csv(filepath)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    before = len(df)
    df.dropna(subset=["TotalCharges"], inplace=True)
    log.info("Dropped %d rows with missing TotalCharges.", before - len(df))

    df.drop(columns=["customerID"], errors="ignore", inplace=True)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """
    Build a ColumnTransformer that scales numerical and one-hot-encodes categorical features.

    Args:
        numeric_features: List of numerical column names.
        categorical_features: List of categorical column names.

    Returns:
        Unfitted ColumnTransformer.
    """
    numeric_pipeline = Pipeline([("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate() -> None:
    """Full training pipeline: load → split → preprocess → train → evaluate → save."""

    df = load_data()

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_features: list[str] = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features: list[str] = X.select_dtypes(include=["object"]).columns.tolist()

    log.info("Numeric features  : %s", numeric_features)
    log.info("Categorical features: %s", categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    log.info("Train size: %d | Test size: %d", len(X_train), len(X_test))

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    log.info("Training RandomForestClassifier …")
    model = RandomForestClassifier(
        n_estimators=200,          # more trees → stable predictions
        max_depth=8,               # slightly deeper to capture more patterns
        min_samples_leaf=5,        # regularise — prevent overfitting on leaf nodes
        class_weight="balanced",   # counteract ~73/27 class imbalance
        random_state=RANDOM_STATE,
        n_jobs=-1,                 # use all CPU cores
    )
    model.fit(X_train_proc, y_train)

    # ── Evaluation ──────────────────────────────────────────────────────────
    y_pred = model.predict(X_test_proc)
    y_proba = model.predict_proba(X_test_proc)[:, 1]

    log.info("Accuracy  : %.4f", accuracy_score(y_test, y_pred))
    log.info("ROC-AUC   : %.4f", roc_auc_score(y_test, y_proba))
    print("\n" + classification_report(y_test, y_pred, target_names=["Retain", "Churn"]))

    # ── Persist artifacts ────────────────────────────────────────────────────
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(preprocessor, MODEL_DIR / "scaler.pkl")
    joblib.dump(model, MODEL_DIR / "trained_model.pkl")
    log.info("Artifacts saved to '%s/'.", MODEL_DIR)


if __name__ == "__main__":
    train_and_evaluate()

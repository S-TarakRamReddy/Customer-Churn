"""
predict.py — ChurnPredictor: Efficient, object-oriented inference utility.
Loads serialized ML artifacts once and exposes a clean prediction API.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd

# ---------------------------------------------------------------------------
# Constants — numeric columns that require explicit coercion
# ---------------------------------------------------------------------------
_NUMERIC_COLS: tuple[str, ...] = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")


class ChurnPredictor:
    """Wraps a trained scikit-learn preprocessor + classifier for single-sample inference."""

    def __init__(
        self,
        model_path: str = "model/trained_model.pkl",
        preprocessor_path: str = "model/scaler.pkl",
    ) -> None:
        """
        Load model artifacts relative to this file's directory.

        Args:
            model_path: Relative path to the trained model pickle.
            preprocessor_path: Relative path to the fitted ColumnTransformer pickle.

        Raises:
            FileNotFoundError: If either artifact is missing.
        """
        base_dir = Path(__file__).parent
        model_full = base_dir / model_path
        preprocessor_full = base_dir / preprocessor_path

        missing = [str(p) for p in (model_full, preprocessor_full) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Model artifact(s) not found: {missing}. Run train_model.py first."
            )

        # joblib.load is already efficient; no further caching needed here.
        self.preprocessor = joblib.load(preprocessor_full)
        self.model = joblib.load(model_full)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, input_data: dict) -> dict:
        """
        Run inference on a single customer record.

        Args:
            input_data: Feature dictionary matching training schema.

        Returns:
            dict with keys:
                - 'prediction'  : 'Churn' | 'Retain'
                - 'probability' : float — P(Churn)
                - 'confidence'  : float — P(predicted class)
                - 'risk_level'  : 'High' | 'Medium' | 'Low'
        """
        df = pd.DataFrame([input_data])

        # Vectorised type coercion — one call instead of a Python loop
        df[list(_NUMERIC_COLS)] = df[list(_NUMERIC_COLS)].apply(
            pd.to_numeric, errors="coerce"
        )

        X_processed = self.preprocessor.transform(df)
        prediction: int = int(self.model.predict(X_processed)[0])
        probability: float = float(self.model.predict_proba(X_processed)[0][1])

        confidence = probability if prediction == 1 else 1.0 - probability
        risk_level = (
            "High" if probability >= 0.65
            else "Medium" if probability >= 0.40
            else "Low"
        )

        return {
            "prediction": "Churn" if prediction == 1 else "Retain",
            "probability": probability,
            "confidence": confidence,
            "risk_level": risk_level,
        }


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _SAMPLE: dict = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }
    predictor = ChurnPredictor()
    print("Prediction:", predictor.predict(_SAMPLE))

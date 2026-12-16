"""
=============================================================
  src/predictor.py  –  Real-Time Prediction Simulation
=============================================================
Provides two prediction modes:
  1. predict_sample()  – predict a single traffic record
  2. simulate_realtime() – loop over random samples, printing results

This module is also used by the Streamlit app for interactive predictions.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  SINGLE PREDICTION
# ──────────────────────────────────────────────────────────────────────────────

def predict_sample(sample: np.ndarray,
                   model,
                   scaler: StandardScaler,
                   label_encoder: LabelEncoder,
                   feature_names: list[str] | None = None
                   ) -> dict:
    """
    Predict the class for a single traffic sample.

    Parameters
    ----------
    sample        : 1-D numpy array of raw feature values
    model         : trained sklearn / XGBoost estimator
    scaler        : fitted StandardScaler (same one used during training)
    label_encoder : fitted LabelEncoder
    feature_names : optional list for display purposes

    Returns
    -------
    dict with keys:
        predicted_class  : string label (e.g. 'DDoS')
        confidence       : float 0-1
        probabilities    : dict {class: prob} for all classes
    """
    # Reshape to 2-D (model expects batch input)
    X = np.array(sample, dtype=np.float32).reshape(1, -1)

    # Replace any inf / NaN (robustness)
    X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)

    # Scale using the SAME scaler fitted on training data
    X_scaled = scaler.transform(X)

    # Predict
    y_num = model.predict(X_scaled)[0]
    predicted_class = label_encoder.inverse_transform([y_num])[0]

    # Confidence
    confidence = 0.0
    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        confidence = float(proba.max())
        probabilities = {
            cls: float(p)
            for cls, p in zip(label_encoder.classes_, proba)
        }

    return {
        "predicted_class": predicted_class,
        "confidence":      confidence,
        "probabilities":   probabilities,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  REAL-TIME SIMULATION
# ──────────────────────────────────────────────────────────────────────────────

def simulate_realtime(X_test: np.ndarray,
                      y_test: np.ndarray,
                      model,
                      scaler: StandardScaler,
                      label_encoder: LabelEncoder,
                      n_samples: int = 10,
                      random_seed: int = 0) -> None:
    """
    Simulate a stream of network packets being classified in real time.

    Picks *n_samples* random rows from X_test, predicts each one, and
    prints the result showing predicted vs. actual label.
    """
    rng = np.random.default_rng(random_seed)
    idx = rng.choice(len(X_test), size=min(n_samples, len(X_test)),
                     replace=False)

    print("\n" + "═" * 60)
    print("   REAL-TIME PREDICTION SIMULATION")
    print("═" * 60)

    # NOTE: X_test is already scaled, so we pass it through a dummy
    # scaler (identity).  We reconstruct raw input via inverse_transform
    # and re-scale inside predict_sample for consistency.
    # Here we bypass scaling since X_test is pre-scaled.

    for rank, i in enumerate(idx, 1):
        # The test set is already scaled; predict directly
        y_pred_num = model.predict(X_test[i].reshape(1, -1))[0]
        y_true_num = y_test[i]

        pred_label = label_encoder.inverse_transform([y_pred_num])[0]
        true_label = label_encoder.inverse_transform([y_true_num])[0]

        confidence = 0.0
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test[i].reshape(1, -1))[0]
            confidence = float(proba.max())

        status = "CORRECT" if y_pred_num == y_true_num else "WRONG"
        threat  = "ATTACK" if pred_label.upper() != "BENIGN" else "BENIGN"

        print(f"[{rank:02d}] {threat:12s}  Predicted: {pred_label:<25s} "
              f"True: {true_label:<25s} Conf: {confidence:.2%}  {status}")

    print("═" * 60 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
#  INTERACTIVE INPUT HELPER
# ──────────────────────────────────────────────────────────────────────────────

def predict_from_dict(feature_dict: dict,
                      feature_names: list[str],
                      model,
                      scaler: StandardScaler,
                      label_encoder: LabelEncoder) -> dict:
    """
    Accept a dict of {feature_name: value} and return a prediction.
    Missing features are filled with 0.
    """
    sample = np.array([feature_dict.get(f, 0.0) for f in feature_names],
                      dtype=np.float32)
    return predict_sample(sample, model, scaler, label_encoder, feature_names)

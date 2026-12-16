"""
src/results.py  -  Train, score and store a full run for the dashboard.

A run is saved to models/last_run.joblib, so the dashboard can open with
the last results instead of training again.
"""

import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from models import get_models, train_models
from preprocessor import full_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_FILE = os.path.join(ROOT, "models", "last_run.joblib")


def score_models(trained, X_test, y_test):
    """Return (score table sorted by F1, predictions for each model)."""
    rows, predictions = [], {}
    for name, model in trained.items():
        y_pred = model.predict(X_test)
        p, r, f, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, y_pred),
                     "Precision": p, "Recall": r, "F1-score": f})
        predictions[name] = y_pred
    table = pd.DataFrame(rows).set_index("Model")
    return table.sort_values("F1-score", ascending=False), predictions


def run_training(df, binary=False, on_step=lambda text: None):
    """Clean the data, train every model, score them and save the run."""
    on_step("Cleaning the data")
    X_train, X_test, y_train, y_test, encoder, scaler, features = \
        full_pipeline(df, binary=binary)

    trained = {}
    for name, model in get_models(len(encoder.classes_)).items():
        on_step(f"Training {name}")
        trained.update(train_models({name: model}, X_train, y_train))

    on_step("Scoring the models")
    scores, predictions = score_models(trained, X_test, y_test)
    run = {"models": trained, "scores": scores, "predictions": predictions,
           "X_test": X_test, "y_test": y_test, "encoder": encoder,
           "scaler": scaler, "features": features, "n_train": len(X_train)}
    os.makedirs(os.path.dirname(RUN_FILE), exist_ok=True)
    joblib.dump(run, RUN_FILE, compress=3)
    return run


def load_last_run():
    """Return the saved run, or None if nothing has been trained yet."""
    return joblib.load(RUN_FILE) if os.path.exists(RUN_FILE) else None

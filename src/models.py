"""
=============================================================
  src/models.py  –  Model Definitions & Training
=============================================================
Each model is documented with:
  - WHY we include it
  - Key hyperparameters explained
  - When it performs well / poorly
"""

import logging
import joblib
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

log = logging.getLogger(__name__)

MODELS_DIR = "models/"


# ──────────────────────────────────────────────────────────────────────────────
#  MODEL CATALOGUE
# ──────────────────────────────────────────────────────────────────────────────

def get_models(n_classes: int) -> dict:
    """
    Return a dictionary of {name: estimator} ready to train.

    We include a diverse set of algorithms spanning different learning
    paradigms so the comparison is meaningful.

    Parameters
    ----------
    n_classes : number of distinct labels in the training set
    """
    models = {}

    # ── 1. Logistic Regression ────────────────────────────────────────────────
    # WHY: Linear baseline.  Fast to train, highly interpretable.
    #      Struggles with non-linear boundaries – expected lower accuracy
    #      but good for understanding feature weights.
    # solver='saga' handles multiclass and large datasets efficiently.
    models["Logistic Regression"] = LogisticRegression(
        max_iter=1000,          # more iterations → better convergence
        solver="saga",          # efficient solver for large datasets
        random_state=42,
        C=1.0,                  # regularisation strength (1/λ); default is fine
        class_weight="balanced" # compensates for class imbalance
    )

    # ── 2. Decision Tree ─────────────────────────────────────────────────────
    # WHY: Non-linear, interpretable, no scaling needed.
    #      Tends to overfit if unconstrained → we limit max_depth.
    #      Good reference for single-tree performance.
    models["Decision Tree"] = DecisionTreeClassifier(
        max_depth=15,           # prevent overfitting
        min_samples_split=20,   # node must have ≥20 samples to split
        min_samples_leaf=10,    # leaf must have ≥10 samples
        class_weight="balanced",
        random_state=42
    )

    # ── 3. Random Forest ─────────────────────────────────────────────────────
    # WHY: Ensemble of trees → reduces overfitting via averaging (bagging).
    #      Robust to outliers and noisy features.  One of the best
    #      off-the-shelf classifiers for tabular data.
    models["Random Forest"] = RandomForestClassifier(
        n_estimators=100,       # 100 trees (good balance speed/accuracy)
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",    # sqrt(n_features) per tree → diverse trees
        n_jobs=-1,
        class_weight="balanced",
        random_state=42
    )

    # ── 4. SVM (Support Vector Machine) ──────────────────────────────────────
    # WHY: Powerful non-linear classifier via kernel trick.
    #      Can be slow on large datasets; we use LinearSVC-style trick via
    #      probability=True so we get confidence scores.
    # NOTE: SVM is very slow on >100 k samples.  We cap training size for
    #       demo; in production use LinearSVC or SGDClassifier instead.
    models["SVM"] = SVC(
        kernel="rbf",           # Radial Basis Function – captures non-linearity
        C=1.0,                  # margin vs. misclassification trade-off
        gamma="scale",          # 1/(n_features * X.var()) – good default
        probability=True,       # needed for confidence scores (slower)
        class_weight="balanced",
        random_state=42,
        cache_size=500          # MB of RAM for kernel cache
    )

    # ── 5. XGBoost (optional) ────────────────────────────────────────────────
    # WHY: Gradient-boosted trees – typically state-of-the-art on tabular
    #      datasets.  Uses an additive ensemble where each tree corrects
    #      the errors of the previous.
    if XGBOOST_AVAILABLE:
        use_gpu = False  # set True if CUDA GPU is available
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,  # shrinkage – lower = more robust, slower
            subsample=0.8,      # row sampling per tree (prevents overfitting)
            colsample_bytree=0.8,  # feature sampling per tree
            eval_metric="mlogloss",
            tree_method="gpu_hist" if use_gpu else "hist",
            n_jobs=-1,
            random_state=42
        )
        log.info("XGBoost model added to catalogue.")
    else:
        log.warning("XGBoost not installed – skipping.  "
                    "Run: pip install xgboost")

    return models


# ──────────────────────────────────────────────────────────────────────────────
#  TRAINING & PERSISTENCE
# ──────────────────────────────────────────────────────────────────────────────

def train_models(models: dict,
                 X_train: np.ndarray,
                 y_train: np.ndarray,
                 svm_sample_limit: int = 50_000
                 ) -> dict:
    """
    Train each model.  Returns the same dict with fitted estimators.

    SVM is capped at *svm_sample_limit* rows because training SVM with
    an RBF kernel scales as O(n²) – on 500 k rows it would take hours.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    trained = {}

    for name, model in models.items():
        log.info("Training: %s …", name)

        X_fit, y_fit = X_train, y_train

        # Cap SVM training size
        if "SVM" in name and len(X_train) > svm_sample_limit:
            idx = np.random.default_rng(42).choice(
                len(X_train), svm_sample_limit, replace=False)
            X_fit, y_fit = X_train[idx], y_train[idx]
            log.warning("  SVM capped at %d samples for speed.", svm_sample_limit)

        model.fit(X_fit, y_fit)
        trained[name] = model
        log.info("  %s trained.", name)

        # Persist to disk
        _save_model(model, name)

    return trained


def load_model(name: str):
    """Load a previously saved model from disk."""
    path = _model_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def _save_model(model, name: str) -> None:
    path = _model_path(name)
    joblib.dump(model, path)
    log.info("  → Saved to %s", path)


def _model_path(name: str) -> str:
    safe = name.replace(" ", "_").lower()
    return os.path.join(MODELS_DIR, f"{safe}.joblib")

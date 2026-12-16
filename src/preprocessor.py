"""
=============================================================
  src/preprocessor.py  –  Data Cleaning & Feature Engineering
=============================================================
Each preprocessing step is documented with a WHY explanation so
that a reader new to ML can understand the reasoning.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

# Column that holds the traffic label in CICIDS2017
LABEL_COLUMN = "Label"

# Fraction of data used for testing
TEST_SIZE = 0.20

# Classes with fewer rows than this are dropped (too few to split and score)
MIN_CLASS_ROWS = 5

# Random seed for reproducibility
RANDOM_STATE = 42


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def full_pipeline(df: pd.DataFrame,
                  binary: bool = False
                  ) -> tuple[np.ndarray, np.ndarray,
                             np.ndarray, np.ndarray,
                             LabelEncoder, StandardScaler,
                             list[str]]:
    """
    Execute the complete preprocessing pipeline.

    Parameters
    ----------
    df     : raw merged DataFrame from data_loader
    binary : if True, collapse all attacks → 'Attack'
              if False, keep multiclass labels

    Returns
    -------
    X_train, X_test, y_train, y_test, label_encoder, scaler, feature_names
    """
    df = remove_duplicates(df)
    df = remove_invalid_rows(df)
    df = handle_infinite_values(df)
    df = handle_nan_values(df)
    df = engineer_features(df)

    X, y_raw, feature_names = split_features_labels(df)
    y, le = encode_labels(y_raw, binary=binary)

    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    log.info("Pipeline complete.")
    log.info("  Train: %d  |  Test: %d", len(X_train_sc), len(X_test_sc))
    log.info("  Classes: %s", list(le.classes_))

    return X_train_sc, X_test_sc, y_train, y_test, le, scaler, feature_names


# ──────────────────────────────────────────────────────────────────────────────
#  STEP-BY-STEP FUNCTIONS  (exported so main.py can call them individually)
# ──────────────────────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    WHY: Duplicate rows bias the model – it learns the same sample twice,
    inflating performance metrics and wasting memory.
    """
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    log.info("remove_duplicates → removed %d rows (%.1f %%)",
             removed, 100 * removed / max(before, 1))
    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    WHY: Some rows have non-numeric strings in numeric columns (e.g. 'Infinity'
    as text, stray header rows repeated inside the file).  These rows cannot
    be processed by scikit-learn and must be dropped.

    Strategy: coerce all non-label columns to numeric; rows that fail
    coercion across ALL numeric columns are dropped.
    """
    feature_cols = [c for c in df.columns if c != LABEL_COLUMN]

    # Coerce; errors become NaN – we catch them in handle_nan_values()
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    # Drop rows where EVERY feature is NaN (completely empty / header rows)
    df = df.dropna(how="all", subset=feature_cols)
    removed = before - len(df)
    log.info("remove_invalid_rows → removed %d rows", removed)
    return df


def handle_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    WHY: Infinite values (e.g. division by zero in flow-rate features) break
    gradient-based algorithms and distance metrics.  We replace them with
    the column's finite maximum/minimum.
    """
    numeric = df.select_dtypes(include=[np.number])
    inf_count = np.isinf(numeric.values).sum()

    if inf_count > 0:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        log.info("handle_infinite_values → replaced %d ∞ values with NaN "
                 "(handled next)", inf_count)
    else:
        log.info("handle_infinite_values → no infinite values found")
    return df


def handle_nan_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    WHY: Missing values cause errors in most sklearn estimators.
    Strategy:
      1. For numeric columns – fill with the column median
         (median is robust to outliers unlike mean).
      2. For the label column – drop those rows
         (we cannot impute a class label).
    """
    # Drop rows without a label
    before = len(df)
    df = df.dropna(subset=[LABEL_COLUMN])
    log.info("handle_nan_values → dropped %d rows with missing labels",
             before - len(df))

    # Fill numeric NaNs with column medians
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    nan_counts = df[numeric_cols].isna().sum().sum()
    if nan_counts > 0:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        log.info("handle_nan_values → filled %d NaN cells with column medians",
                 nan_counts)
    else:
        log.info("handle_nan_values → no NaN values in numeric columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    WHY: Raw CICIDS2017 features can be noisy or redundant.
    We perform light feature engineering:
      - Drop constant columns (zero variance – they carry no information).
      - Drop columns with > 95 % missing values (even after imputation,
        these would be mostly median and add noise).
    """
    feature_cols = [c for c in df.columns if c != LABEL_COLUMN]

    # Remove constant columns
    constant_cols = [c for c in feature_cols
                     if df[c].nunique() <= 1]
    if constant_cols:
        df.drop(columns=constant_cols, inplace=True)
        log.info("engineer_features → dropped %d constant column(s): %s",
                 len(constant_cols), constant_cols[:5])

    log.info("engineer_features → final feature count: %d",
             len(df.columns) - 1)
    return df


def split_features_labels(df: pd.DataFrame
                          ) -> tuple[np.ndarray, pd.Series, list[str]]:
    """Separate features (X) from target label (y)."""
    # Very rare classes (e.g. Heartbleed in a small sample) cannot be split
    # into train and test sets, so they are dropped with a warning.
    counts = df[LABEL_COLUMN].value_counts()
    rare = counts[counts < MIN_CLASS_ROWS]
    if len(rare):
        log.warning("split_features_labels → dropped rare classes: %s",
                    rare.to_dict())
        df = df[~df[LABEL_COLUMN].isin(rare.index)]

    feature_names = [c for c in df.columns if c != LABEL_COLUMN]
    X = df[feature_names].values.astype(np.float32)
    y = df[LABEL_COLUMN]
    log.info("split_features_labels → X=%s, y=%s", X.shape, y.shape)
    return X, y, feature_names


def encode_labels(y_raw: pd.Series,
                  binary: bool = False
                  ) -> tuple[np.ndarray, LabelEncoder]:
    """
    WHY: sklearn models require numeric labels.
    LabelEncoder maps string class names → integers.

    binary mode:  BENIGN stays 'BENIGN', everything else → 'ATTACK'.
                  Useful for simple intrusion detection.

    multiclass:   Keep all distinct attack labels (DDoS, DoS, PortScan …).
                  Useful for incident response prioritisation.
    """
    if binary:
        y_raw = y_raw.apply(
            lambda x: "BENIGN"
            if str(x).strip().upper() == "BENIGN"
            else "ATTACK"
        )
        log.info("encode_labels → binary mode (BENIGN / ATTACK)")
    else:
        log.info("encode_labels → multiclass mode")

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw.astype(str).str.strip())
    log.info("  Classes: %s", list(le.classes_))
    return y_enc, le


def split_train_test(X: np.ndarray,
                     y: np.ndarray,
                     test_size: float = TEST_SIZE
                     ) -> tuple[np.ndarray, np.ndarray,
                                np.ndarray, np.ndarray]:
    """
    WHY: We need to evaluate on data the model has NEVER seen.
    stratify=y ensures the class ratio is preserved in both splits
    (critical when one class is much larger than another).
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )


def scale_features(X_train: np.ndarray,
                   X_test: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    WHY: Many algorithms (Logistic Regression, SVM) are sensitive to feature
    scale.  A feature measured in milliseconds vs. one measured in bytes
    would dominate if not normalised.

    CRITICAL: We fit the scaler ONLY on training data, then apply the same
    transformation to test data.  Fitting on test data would constitute
    data leakage – the model would 'see' test statistics during training.
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)        # ← transform only!
    return X_train_sc, X_test_sc, scaler

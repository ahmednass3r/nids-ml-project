"""
=============================================================
  main.py  –  ML-Based Network Intrusion Detection System
=============================================================
Master script that orchestrates the entire pipeline:

  1. Data Loading
  2. Exploratory Data Analysis
  3. Data Cleaning & Preprocessing
  4. Feature Engineering
  5. Model Training
  6. Model Evaluation
  7. Visualisation
  8. Real-Time Prediction Simulation
  9. Final Summary

Run:
    python main.py
    python main.py --binary       # binary classification only
    python main.py --sample 0.1   # use 10 % of data (quick test)
    python main.py --data data/   # custom data directory
"""

import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

# ── Ensure src/ is on the path ─────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader  import load_dataset
from preprocessor import (remove_duplicates, remove_invalid_rows,
                           handle_infinite_values, handle_nan_values,
                           engineer_features, split_features_labels,
                           encode_labels, split_train_test, scale_features,
                           LABEL_COLUMN)
from models       import get_models, train_models
from evaluator    import (evaluate_all, plot_confusion_matrix,
                          plot_model_comparison, plot_class_distribution,
                          plot_correlation_heatmap, plot_feature_importance,
                          plot_roc_curves)
from predictor    import simulate_realtime

# ──────────────────────────────────────────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  CLI ARGUMENTS
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="ML-Based Network Intrusion Detection System")
    p.add_argument("--data",   default="data/",
                   help="Directory containing CICIDS2017 CSV files")
    p.add_argument("--binary", action="store_true",
                   help="Binary classification: BENIGN vs ATTACK")
    p.add_argument("--sample", type=float, default=None,
                   help="Fraction of data to sample (e.g. 0.1 for 10 %%)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip saving / showing plots (useful in headless environments)")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    save_plots = not args.no_plots
    t0 = time.time()

    banner = """
╔══════════════════════════════════════════════════════════════╗
║   ML-Based Network Intrusion Detection System (CICIDS2017)   ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 1: DATA LOADING
    # ──────────────────────────────────────────────────────────────────────────
    log.info("STEP 1 ▶ Loading dataset from '%s' …", args.data)
    df_raw = load_dataset(data_dir=args.data, sample_frac=args.sample)
    log.info("Raw dataset: %d rows × %d columns", *df_raw.shape)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 2: EXPLORATORY DATA ANALYSIS
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 2 ▶ Exploratory Data Analysis")
    log.info("Column list:\n%s", df_raw.dtypes.to_string())
    log.info("Label distribution:\n%s",
             df_raw[LABEL_COLUMN].value_counts().to_string())

    if save_plots:
        plot_class_distribution(df_raw[LABEL_COLUMN], save=True)
        plot_correlation_heatmap(df_raw, top_n=20, save=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 3-4: CLEANING & FEATURE ENGINEERING
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 3-4 ▶ Cleaning & Feature Engineering")
    df = df_raw.copy()
    df = remove_duplicates(df)
    df = remove_invalid_rows(df)
    df = handle_infinite_values(df)
    df = handle_nan_values(df)
    df = engineer_features(df)
    log.info("Clean dataset: %d rows × %d columns", *df.shape)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 5: LABEL ENCODING
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 5 ▶ Encoding Labels  (binary=%s)", args.binary)
    X_raw, y_raw_series, feature_names = split_features_labels(df)
    y_enc, label_encoder = encode_labels(y_raw_series, binary=args.binary)
    label_names = list(label_encoder.classes_)
    log.info("Classes (%d): %s", len(label_names), label_names)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 6: TRAIN/TEST SPLIT
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 6 ▶ Train / Test Split (80 / 20)")
    X_train, X_test, y_train, y_test = split_train_test(X_raw, y_enc)
    log.info("Train: %d samples  |  Test: %d samples", len(X_train), len(X_test))

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 7: FEATURE SCALING
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 7 ▶ Scaling Features (StandardScaler)")
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 8: MODEL TRAINING
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 8 ▶ Training Models …")
    n_classes = len(label_names)
    models_catalogue = get_models(n_classes)
    trained_models = train_models(models_catalogue, X_train_sc, y_train)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 9: EVALUATION
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 9 ▶ Evaluating Models …")
    results_df = evaluate_all(trained_models, X_test_sc, y_test, label_names)

    best_model_name = results_df["F1-Score"].idxmax()
    best_model      = trained_models[best_model_name]
    log.info("\nBest Model: %s  (F1=%.4f)",
             best_model_name, results_df.loc[best_model_name, "F1-Score"])

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 10-12: VISUALISATIONS & FEATURE IMPORTANCE
    # ──────────────────────────────────────────────────────────────────────────
    if save_plots:
        log.info("\nSTEP 10-12 ▶ Generating Visualisations …")
        plot_model_comparison(results_df, save=True)
        plot_roc_curves(trained_models, X_test_sc, y_test, save=True)

        # Confusion matrix for best model
        plot_confusion_matrix(best_model, X_test_sc, y_test,
                              label_names, best_model_name, save=True)

        # Feature importance for tree-based models
        for name in ["Random Forest", "Decision Tree", "XGBoost"]:
            if name in trained_models:
                plot_feature_importance(trained_models[name],
                                        feature_names, name,
                                        top_n=20, save=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 13: REAL-TIME PREDICTION SIMULATION
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nSTEP 13 ▶ Real-Time Prediction Simulation")
    simulate_realtime(X_test_sc, y_test, best_model,
                      scaler, label_encoder, n_samples=15)

    # ──────────────────────────────────────────────────────────────────────────
    #  STEP 15: FINAL SUMMARY
    # ──────────────────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "═" * 60)
    print("  FINAL SUMMARY")
    print("═" * 60)
    print(results_df.round(4).to_string())
    print(f"\nBest Model    : {best_model_name}")
    print(f"   F1-Score       : {results_df.loc[best_model_name, 'F1-Score']:.4f}")
    print(f"   Accuracy       : {results_df.loc[best_model_name, 'Accuracy']:.4f}")
    print(f"\n⏱   Total Time    : {elapsed:.1f} s")
    print(f"Outputs saved in: outputs/")
    print("═" * 60)
    print("\nTo launch the Streamlit web app:")
    print("   streamlit run app/streamlit_app.py\n")


if __name__ == "__main__":
    main()

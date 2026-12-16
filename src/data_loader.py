"""
=============================================================
  src/data_loader.py  –  Data Loading & Merging
=============================================================
Responsible for:
  - Discovering all CSV files in the data/ directory
  - Loading and merging them into a single DataFrame
  - Performing initial memory optimisation
  - Cleaning column names

WHY do we merge multiple CSVs?
    CICIDS2017 is split into daily capture files (Monday–Friday).
    Each day has different attack scenarios.  We need ALL days to
    train a general-purpose model.
"""

import os
import glob
import logging
import pandas as pd
import numpy as np

# ── Configure module-level logger ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s │ %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  PUBLIC INTERFACE
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset(data_dir: str = "data/",
                 sample_frac: float | None = None) -> pd.DataFrame:
    """
    Load and merge all CSV files found in *data_dir*.

    Parameters
    ----------
    data_dir    : path to the folder containing CICIDS2017 CSVs
    sample_frac : optional fraction (0–1) to sample for quick testing.
                  E.g. 0.1 → use 10 % of each file.

    Returns
    -------
    pd.DataFrame  – merged, memory-optimised dataset
    """
    csv_paths = _discover_csvs(data_dir)
    frames = [_load_single_csv(p, sample_frac) for p in csv_paths]
    df = pd.concat(frames, ignore_index=True)

    log.info("Merged shape: %s", df.shape)
    df = _clean_column_names(df)
    df = _optimise_dtypes(df)
    return df


# ──────────────────────────────────────────────────────────────────────────────
#  PRIVATE HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _discover_csvs(data_dir: str) -> list[str]:
    """Return sorted list of CSV paths; raise if none found."""
    pattern = os.path.join(data_dir, "**", "*.csv")
    paths = sorted(glob.glob(pattern, recursive=True))

    if not paths:
        # ── Fallback: look one level up (useful when running from src/) ──────
        pattern2 = os.path.join("..", data_dir, "*.csv")
        paths = sorted(glob.glob(pattern2))

    if not paths:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'.  "
            "Please download CICIDS2017 and place the CSVs inside the data/ folder."
        )

    log.info("Found %d CSV file(s):", len(paths))
    for p in paths:
        log.info("  • %s", p)
    return paths


def _load_single_csv(path: str,
                     sample_frac: float | None) -> pd.DataFrame:
    """Read one CSV; strip whitespace from column names; optionally sample."""
    log.info("Loading %s …", os.path.basename(path))
    df = pd.read_csv(path, low_memory=False)

    if sample_frac is not None:
        df = df.sample(frac=sample_frac, random_state=42)
        log.info("  → Sampled to %d rows", len(df))
    else:
        log.info("  → %d rows × %d cols", *df.shape)

    return df


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip leading/trailing whitespace from column headers.
    CICIDS2017 CSVs notoriously have spaces in column names
    (e.g. ' Label', 'Destination Port ').
    """
    df.columns = df.columns.str.strip()
    return df


def _optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast numeric columns to smaller dtypes where safe.

    WHY: CICIDS2017 can exceed 2 GB.  Downcasting float64 → float32
    and int64 → int32 halves memory usage with negligible precision loss
    for our ML task.
    """
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    return df

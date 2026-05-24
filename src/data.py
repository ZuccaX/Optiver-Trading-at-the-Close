"""Data-loading helpers for prepared Optiver experiment files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DL_DATA_DIR, TARGET_COL, XGB_DATA_DIR, XGB_FEATURES


def load_xgb_split(
    split: str,
    data_dir: Path = XGB_DATA_DIR,
    features: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a prepared XGBoost CSV split."""
    features = features or XGB_FEATURES
    path = data_dir / f"xgb_{split}.csv"
    df = pd.read_csv(path)
    return df, df[features].to_numpy(), df[target_col].to_numpy()


def load_npz_split(split: str, data_dir: Path = DL_DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Load a prepared deep-learning NPZ split."""
    path = data_dir / f"dl_{split}.npz"
    data = np.load(path)
    return data["X"], data["y"]

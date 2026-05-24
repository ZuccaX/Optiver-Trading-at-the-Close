"""Late-fusion ensemble utilities."""

from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.metrics import mean_absolute_error


def weighted_average(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Combine model predictions with normalized weights.

    Args:
        predictions: Array of shape ``(n_samples, n_models)``.
        weights: Array of shape ``(n_models,)``.
    """
    predictions = np.asarray(predictions, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if predictions.ndim != 2:
        raise ValueError("predictions must have shape (n_samples, n_models)")
    if weights.ndim != 1 or weights.shape[0] != predictions.shape[1]:
        raise ValueError("weights must have one value per model")
    if np.isclose(weights.sum(), 0.0):
        raise ValueError("weights must not sum to zero")
    weights = weights / weights.sum()
    return predictions @ weights


def grid_search_weights(
    predictions: np.ndarray,
    y_true: np.ndarray,
    step: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Find non-negative ensemble weights that minimize validation MAE."""
    predictions = np.asarray(predictions, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    n_models = predictions.shape[1]
    grid = np.arange(0.0, 1.0 + step / 2, step)

    best_weights: np.ndarray | None = None
    best_mae = float("inf")
    for weights in product(grid, repeat=n_models):
        weights_arr = np.asarray(weights, dtype=float)
        if not np.isclose(weights_arr.sum(), 1.0):
            continue
        pred = weighted_average(predictions, weights_arr)
        mae = mean_absolute_error(y_true, pred)
        if mae < best_mae:
            best_mae = float(mae)
            best_weights = weights_arr

    if best_weights is None:
        raise RuntimeError("No valid weight combination found")
    return best_weights, best_mae

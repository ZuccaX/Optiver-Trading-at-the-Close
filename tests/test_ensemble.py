import numpy as np
import pytest

from optiver_close.ensemble import grid_search_weights, weighted_average


def test_weighted_average_normalizes_weights():
    preds = np.array([[1.0, 3.0], [2.0, 4.0]])
    result = weighted_average(preds, np.array([1.0, 1.0]))
    np.testing.assert_allclose(result, np.array([2.0, 3.0]))


def test_weighted_average_rejects_shape_mismatch():
    preds = np.array([[1.0, 3.0], [2.0, 4.0]])
    with pytest.raises(ValueError):
        weighted_average(preds, np.array([1.0, 1.0, 1.0]))


def test_grid_search_weights_prefers_better_model():
    y_true = np.array([1.0, 2.0, 3.0])
    preds = np.column_stack([y_true, y_true + 10.0])
    weights, mae = grid_search_weights(preds, y_true, step=0.5)
    np.testing.assert_allclose(weights, np.array([1.0, 0.0]))
    assert mae == 0.0

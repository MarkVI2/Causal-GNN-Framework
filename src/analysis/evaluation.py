"""Utility functions for evaluating prediction algorithms.

Provides:
  - `evaluate`: simple classification accuracy for cluster predictions.
  - `results_to_dataframe`: reshape nested results dictionaries produced
    by experiments into a tidy `pandas.DataFrame` for downstream analysis
    and plotting.
"""

import numpy as np
import pandas as pd


def evaluate(predictions, true_clusters) -> float:
    """Compute simple accuracy for cluster predictions.

    Accuracy is defined as the fraction of prediction values that exactly
    match the corresponding true cluster label.

    Args:
        predictions (Sequence[int]): Predicted cluster labels.
        true_clusters (Sequence[int]): Ground-truth cluster labels.

    Returns:
        float: Accuracy in ``[0, 1]``. Returns ``0.0`` if ``predictions`` is
        empty to avoid division by zero.
    """
    correct = sum(p == t for p, t in zip(predictions, true_clusters))
    return correct / len(true_clusters) if predictions else 0.0


def results_to_dataframe(results_dict):
    """Convert nested accuracy results into a tidy DataFrame.

    Input format (nested mapping):
        ``{ method_name: { m_value: accuracy_float, ... }, ... }``

    Each (method, m_value, accuracy) triple is transformed into one row.

    Args:
        results_dict (dict): Nested dictionary mapping
            method (str) -> dict mapping observed edges ``m`` (int) ->
            accuracy (float).

    Returns:
        pandas.DataFrame: Columns ``['method', 'm_observed', 'accuracy']``.
    """
    rows = []
    for method, m_dict in results_dict.items():
        for m, acc in m_dict.items():
            rows.append({"method": method, "m_observed": m, "accuracy": acc})
    
    # Enforce column order to match expected format: method, m_observed, accuracy
    return pd.DataFrame(rows, columns=["method", "m_observed", "accuracy"])

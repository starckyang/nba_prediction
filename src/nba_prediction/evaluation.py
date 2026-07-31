from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def evaluate_predictions(y_true: pd.Series, y_proba: np.ndarray) -> dict[str, float]:
    positive_probability = _positive_class_probability(y_proba)
    y_pred = (positive_probability >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, positive_probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, positive_probability)),
    }
    metrics["roc_auc"] = float(roc_auc_score(y_true, positive_probability)) if y_true.nunique() == 2 else float("nan")
    return metrics


def _positive_class_probability(y_proba: np.ndarray) -> np.ndarray:
    if y_proba.ndim == 1:
        return y_proba
    if y_proba.shape[1] == 1:
        return y_proba[:, 0]
    return y_proba[:, 1]

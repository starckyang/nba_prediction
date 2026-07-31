from __future__ import annotations

from dataclasses import dataclass
import ctypes
import importlib.util
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ProbabilisticModel(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ProbabilisticModel":
        ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        ...


@dataclass
class HomeTeamBaseline:
    """Baseline that always predicts the home team wins."""

    probability: float = 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HomeTeamBaseline":
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.full(len(X), self.probability, dtype=float)
        return np.column_stack([1 - positive, positive])


def majority_baseline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )


def logistic_regression_model(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2_000,
                    C=1.0,
                    class_weight=None,
                    random_state=random_state,
                ),
            ),
        ]
    )


def xgboost_model(random_state: int = 42) -> Pipeline:
    _load_openmp_runtime_if_available()
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("Install xgboost to train the XGBoost model.") from exc

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=1.0,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def model_registry(random_state: int = 42) -> dict[str, ProbabilisticModel]:
    return {
        "majority_baseline": majority_baseline(),
        "home_team_baseline": HomeTeamBaseline(),
        "logistic_regression": logistic_regression_model(random_state=random_state),
        "xgboost": xgboost_model(random_state=random_state),
    }


def _load_openmp_runtime_if_available() -> None:
    """Load a bundled OpenMP runtime before importing XGBoost on macOS.

    Some macOS Python wheels ship XGBoost without a system libomp install.
    scikit-learn wheels often include libomp, so loading it globally first
    gives XGBoost the runtime it needs without relying on Homebrew.
    """
    sklearn_spec = importlib.util.find_spec("sklearn")
    if sklearn_spec is None or sklearn_spec.origin is None:
        return

    sklearn_dir = Path(sklearn_spec.origin).parent
    candidates = [
        sklearn_dir / ".dylibs" / "libomp.dylib",
        sklearn_dir.parent / "sklearn" / ".dylibs" / "libomp.dylib",
    ]
    for candidate in candidates:
        if candidate.exists():
            existing_path = os.environ.get("DYLD_LIBRARY_PATH", "")
            dylib_dir = str(candidate.parent)
            if dylib_dir not in existing_path.split(os.pathsep):
                os.environ["DYLD_LIBRARY_PATH"] = (
                    dylib_dir if not existing_path else f"{dylib_dir}{os.pathsep}{existing_path}"
                )
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            return

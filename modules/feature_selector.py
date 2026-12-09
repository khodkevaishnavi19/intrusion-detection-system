"""
modules/feature_selector.py
────────────────────────────
Three-stage feature selection pipeline:
  1. Variance threshold  — removes near-constant features
  2. Correlation filter  — removes highly correlated features
  3. SelectKBest (f_classif) — keeps top-N informative features

Usage:
    from modules.feature_selector import FeatureSelector
    fs = FeatureSelector(dataset="CIC-IDS2017")
    X_train_sel, X_test_sel = fs.fit_transform(X_train, y_train, X_test)
    selected_names = fs.selected_feature_names
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.feature_selection import (
    SelectKBest, f_classif, VarianceThreshold
)

import config
from utils.logger import get_logger

log = get_logger(__name__)


class FeatureSelector:
    """Three-stage feature selection: Variance → Correlation → SelectKBest."""

    def __init__(
        self,
        dataset: str = "CIC-IDS2017",
        n_features: int = config.N_TOP_FEATURES,
        variance_thresh: float = config.VARIANCE_THRESH,
        corr_thresh: float = 0.95,
    ):
        self.dataset         = dataset
        self.n_features      = n_features
        self.variance_thresh = variance_thresh
        self.corr_thresh     = corr_thresh

        self._var_selector   = VarianceThreshold(threshold=variance_thresh)
        self._kbest          = SelectKBest(score_func=f_classif, k=n_features)
        self._fitted         = False
        self._selected_mask  = None
        self._selected_names: List[str] = []
        self._corr_drop_idx: List[int]  = []

    # ── FIT + TRANSFORM ──────────────────────────────────────────────────────
    def fit_transform(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        feature_names: List[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit on training data, transform both train and test.

        Returns:
            X_train_sel, X_test_sel
        """
        log.info(f"[FeatureSelector] Input shape: {X_train.shape}")
        n_cols = X_train.shape[1]
        names  = feature_names if feature_names else [f"f{i}" for i in range(n_cols)]

        # ── Stage 1: Variance threshold ──────────────────────────────────────
        X_var = self._var_selector.fit_transform(X_train)
        X_var_test = self._var_selector.transform(X_test)
        var_mask = self._var_selector.get_support()
        names_after_var = [names[i] for i in range(n_cols) if var_mask[i]]
        log.info(f"  After variance filter: {X_var.shape[1]} features")

        # ── Stage 2: Correlation filter ──────────────────────────────────────
        X_var_df = pd.DataFrame(X_var, columns=names_after_var)
        corr_mask = self._correlation_filter(X_var_df)
        X_corr      = X_var[:, corr_mask]
        X_corr_test = X_var_test[:, corr_mask]
        names_after_corr = [names_after_var[i] for i in range(len(names_after_var)) if corr_mask[i]]
        log.info(f"  After correlation filter: {X_corr.shape[1]} features")

        # ── Stage 3: SelectKBest ──────────────────────────────────────────────
        k = min(self.n_features, X_corr.shape[1])
        self._kbest.set_params(k=k)
        X_sel      = self._kbest.fit_transform(X_corr, y_train)
        X_sel_test = self._kbest.transform(X_corr_test)
        kbest_mask = self._kbest.get_support()
        self._selected_names = [names_after_corr[i]
                                 for i in range(len(names_after_corr)) if kbest_mask[i]]
        log.info(f"  After SelectKBest (k={k}): {X_sel.shape[1]} features")
        log.info(f"  Selected: {self._selected_names}")

        self._fitted = True
        self._save()
        return X_sel.astype(np.float32), X_sel_test.astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted selector to new data (inference)."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() first.")
        X_var   = self._var_selector.transform(X)
        names_v = list(range(X_var.shape[1]))
        X_corr  = X_var[:, self._corr_mask]
        X_sel   = self._kbest.transform(X_corr)
        return X_sel.astype(np.float32)

    # ── CORRELATION FILTER ───────────────────────────────────────────────────
    def _correlation_filter(self, df: pd.DataFrame) -> np.ndarray:
        """Return boolean mask removing highly-correlated features."""
        corr_matrix = df.corr().abs()
        upper       = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [
            col for col in upper.columns
            if any(upper[col] > self.corr_thresh)
        ]
        keep_mask = np.array([col not in to_drop for col in df.columns])
        self._corr_mask = keep_mask
        log.info(f"  Correlation filter dropped {len(to_drop)} features")
        return keep_mask

    # ── PERSIST ──────────────────────────────────────────────────────────────
    def _save(self) -> None:
        path = (config.SELECTOR_CICIDS
                if self.dataset == "CIC-IDS2017"
                else config.SELECTOR_NSLKDD)
        joblib.dump(self, path)
        log.info(f"  FeatureSelector saved → {path}")

    @classmethod
    def load(cls, dataset: str = "CIC-IDS2017") -> "FeatureSelector":
        path = (config.SELECTOR_CICIDS
                if dataset == "CIC-IDS2017"
                else config.SELECTOR_NSLKDD)
        obj = joblib.load(path)
        log.info(f"  FeatureSelector loaded ← {path}")
        return obj

    # ── PROPERTIES ───────────────────────────────────────────────────────────
    @property
    def selected_feature_names(self) -> List[str]:
        if not self._fitted:
            raise RuntimeError("Call fit_transform() first.")
        return self._selected_names

    @property
    def n_selected(self) -> int:
        return len(self._selected_names)

    def feature_scores(self) -> dict:
        """Return feature → F-score dict for reporting."""
        if not self._fitted:
            return {}
        return dict(zip(self._selected_names, self._kbest.scores_[self._kbest.get_support()]))


if __name__ == "__main__":
    # Quick smoke-test with random data
    rng = np.random.default_rng(42)
    X = rng.random((1000, 50)).astype(np.float32)
    y = rng.integers(0, 3, 1000)
    fs = FeatureSelector(n_features=10)
    Xtr, Xte = fs.fit_transform(X, y, X[:200])
    print("Selected features:", fs.selected_feature_names)
    print("Shapes:", Xtr.shape, Xte.shape)

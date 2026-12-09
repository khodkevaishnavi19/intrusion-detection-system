"""
modules/ml_model.py
"""

import os
import json
import joblib
import numpy as np
from typing import Dict, List

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, accuracy_score, confusion_matrix
)

import config
from utils.logger import get_logger

log = get_logger(__name__)


class MLEnsemble:
    RF_WEIGHT = 0.65
    LR_WEIGHT = 0.35

    def __init__(self, dataset: str = "CIC-IDS2017", class_names: List[str] = None):
        self.dataset     = dataset
        self.class_names = class_names or []
        self._trained    = False

        self.rf = RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            max_depth=config.RF_MAX_DEPTH,
            random_state=config.RANDOM_STATE,
            n_jobs=config.RF_N_JOBS,
            class_weight="balanced",
        )
        self.lr = LogisticRegression(
            max_iter=config.LR_MAX_ITER,
            C=config.LR_C,
            random_state=config.RANDOM_STATE,
            n_jobs=config.RF_N_JOBS,
            class_weight="balanced",
            solver="lbfgs",
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        log.info("[MLEnsemble] Training Random Forest ...")
        self.rf.fit(X_train, y_train)
        log.info("[MLEnsemble] Training Logistic Regression ...")
        self.lr.fit(X_train, y_train)
        self._trained = True
        self._save()
        log.info("[MLEnsemble] Training complete — models saved.")

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        if not self._trained:
            raise RuntimeError("Call train() first.")

        y_pred = self.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)

        # Only use labels present in test set or predictions (fixes NSL-KDD OTHER class issue)
        present_labels = sorted(set(np.unique(y_test)) | set(np.unique(y_pred)))
        present_names  = (
            [self.class_names[i] for i in present_labels]
            if self.class_names else None
        )

        report = classification_report(
            y_test, y_pred,
            labels=present_labels,
            target_names=present_names,
            output_dict=True,
            zero_division=0,
        )
        cm     = confusion_matrix(y_test, y_pred, labels=present_labels).tolist()
        rf_acc = accuracy_score(y_test, self.rf.predict(X_test))
        lr_acc = accuracy_score(y_test, self.lr.predict(X_test))

        log.info(f"  Ensemble Accuracy : {acc:.4f}")
        log.info(f"  RF Accuracy       : {rf_acc:.4f}")
        log.info(f"  LR Accuracy       : {lr_acc:.4f}")

        result = {
            "ensemble_accuracy": round(acc, 4),
            "rf_accuracy":       round(rf_acc, 4),
            "lr_accuracy":       round(lr_acc, 4),
            "classification_report": report,
            "confusion_matrix":  cm,
        }

        report_path = os.path.join(
            config.MODELS_DIR,
            f"ml_report_{self.dataset.lower().replace('-','')}.json"
        )
        with open(report_path, "w") as f:
            json.dump(result, f, indent=2)
        log.info(f"  Report saved → {report_path}")
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("Call train() first.")
        rf_proba = self.rf.predict_proba(X)
        lr_proba = self.lr.predict_proba(X)
        return self.RF_WEIGHT * rf_proba + self.LR_WEIGHT * lr_proba

    def malicious_confidence(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        if self.class_names:
            try:
                benign_idx = self.class_names.index("BENIGN")
                return 1.0 - proba[:, benign_idx]
            except ValueError:
                pass
        return 1.0 - proba[:, 0]

    def feature_importances(self, feature_names: List[str] = None) -> Dict[str, float]:
        if not self._trained:
            return {}
        imp   = self.rf.feature_importances_
        names = feature_names or [f"f{i}" for i in range(len(imp))]
        return dict(sorted(zip(names, imp.tolist()), key=lambda x: x[1], reverse=True))

    def _save(self) -> None:
        rf_path = config.RF_MODEL_CICIDS  if self.dataset == "CIC-IDS2017" else config.RF_MODEL_NSLKDD
        lr_path = config.LR_MODEL_CICIDS  if self.dataset == "CIC-IDS2017" else config.LR_MODEL_NSLKDD
        joblib.dump(self.rf, rf_path)
        joblib.dump(self.lr, lr_path)
        log.info(f"  RF saved  → {rf_path}")
        log.info(f"  LR saved  → {lr_path}")

    @classmethod
    def load(cls, dataset: str = "CIC-IDS2017", class_names: List[str] = None) -> "MLEnsemble":
        obj     = cls(dataset=dataset, class_names=class_names)
        rf_path = config.RF_MODEL_CICIDS  if dataset == "CIC-IDS2017" else config.RF_MODEL_NSLKDD
        lr_path = config.LR_MODEL_CICIDS  if dataset == "CIC-IDS2017" else config.LR_MODEL_NSLKDD
        if not os.path.exists(rf_path):
            raise FileNotFoundError(f"RF model not found: {rf_path}")
        obj.rf       = joblib.load(rf_path)
        obj.lr       = joblib.load(lr_path)
        obj._trained = True
        log.info(f"[MLEnsemble] Loaded from {rf_path} & {lr_path}")
        return obj
"""
modules/dl_model.py
────────────────────
Builds, trains, and persists the LSTM deep learning model.

Architecture:
    Input (timesteps=1, features=N)
      → LSTM(128) + Dropout(0.3)
      → LSTM(64)  + Dropout(0.3)
      → Dense(64, relu) + Dropout(0.2)
      → Dense(n_classes, softmax)
"""

import os
import json
import numpy as np
from typing import Dict, List, Optional

import config
from utils.logger import get_logger

log = get_logger(__name__)


def _import_tf():
    import tensorflow as tf
    from tensorflow.keras.models    import Sequential, load_model
    from tensorflow.keras.layers    import LSTM, Dense, Dropout, Input
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )
    from tensorflow.keras.utils import to_categorical
    return (tf, Sequential, load_model, LSTM, Dense, Dropout, Input,
            Adam, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, to_categorical)


class LSTMModel:
    """LSTM-based deep learning classifier for network intrusion detection."""

    def __init__(
        self,
        n_features:  int,
        n_classes:   int,
        dataset:     str = "CIC-IDS2017",
        class_names: List[str] = None,
    ):
        self.n_features  = n_features
        self.n_classes   = n_classes
        self.dataset     = dataset
        self.class_names = class_names or []
        self._trained    = False
        self.model       = None

    # ── BUILD ────────────────────────────────────────────────────────────────
    def _build(self):
        (tf, Sequential, _, LSTM, Dense, Dropout, Input,
         Adam, *_) = _import_tf()

        model = Sequential([
            Input(shape=(config.LSTM_TIMESTEPS, self.n_features)),
            LSTM(config.LSTM_UNITS_1, return_sequences=True),
            Dropout(config.LSTM_DROPOUT),
            LSTM(config.LSTM_UNITS_2, return_sequences=False),
            Dropout(config.LSTM_DROPOUT),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(self.n_classes, activation="softmax"),
        ])
        model.compile(
            optimizer=Adam(learning_rate=config.LSTM_LEARNING_RATE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        log.info("[LSTMModel] Model summary:")
        model.summary(print_fn=log.info)
        return model

    # ── TRAIN ────────────────────────────────────────────────────────────────
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ) -> Dict:
        (_, _, _, _, _, _, _, _,
         EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, _) = _import_tf()

        log.info("[LSTMModel] Building LSTM model ...")
        self.model = self._build()

        X_tr_3d  = X_train.reshape(-1, config.LSTM_TIMESTEPS, self.n_features)
        val_data = None
        if X_val is not None and y_val is not None:
            val_data = (X_val.reshape(-1, config.LSTM_TIMESTEPS, self.n_features), y_val)

        model_path = (config.LSTM_MODEL_CICIDS
                      if self.dataset == "CIC-IDS2017"
                      else config.LSTM_MODEL_NSLKDD)

        monitor = "val_loss" if val_data else "loss"
        callbacks = [
            EarlyStopping(monitor=monitor, patience=5, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=3, verbose=1),
            ModelCheckpoint(
                filepath=model_path, save_best_only=True,
                monitor="val_accuracy" if val_data else "accuracy", verbose=0,
            ),
        ]

        log.info(f"[LSTMModel] Training for up to {config.LSTM_EPOCHS} epochs ...")
        history = self.model.fit(
            X_tr_3d, y_train,
            validation_data=val_data,
            epochs=config.LSTM_EPOCHS,
            batch_size=config.LSTM_BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
        self._trained = True

        hist_dict = {k: [float(v) for v in vals]
                     for k, vals in history.history.items()}

        hist_path = os.path.join(
            config.MODELS_DIR,
            f"lstm_history_{self.dataset.lower().replace('-','')}.json"
        )
        with open(hist_path, "w") as f:
            json.dump(hist_dict, f, indent=2)

        final_acc = hist_dict.get("accuracy", [0])[-1]
        final_val = hist_dict.get("val_accuracy", [None])[-1]
        log.info(f"[LSTMModel] Final train acc: {final_acc:.4f}"
                 + (f", val acc: {final_val:.4f}" if final_val else ""))
        return hist_dict

    # ── EVALUATE ─────────────────────────────────────────────────────────────
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        if not self._trained or self.model is None:
            raise RuntimeError("Call train() or load() first.")

        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        y_pred = self.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)

        # Only use labels present in test set or predictions (fixes missing-class crash)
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
        cm = confusion_matrix(y_test, y_pred, labels=present_labels).tolist()
        log.info(f"[LSTMModel] Test accuracy: {acc:.4f}")

        result = {
            "lstm_accuracy":         round(acc, 4),
            "classification_report": report,
            "confusion_matrix":      cm,
        }

        report_path = os.path.join(
            config.MODELS_DIR,
            f"lstm_report_{self.dataset.lower().replace('-','')}.json"
        )
        with open(report_path, "w") as f:
            json.dump(result, f, indent=2)
        return result

    # ── PREDICT ──────────────────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._trained or self.model is None:
            raise RuntimeError("Call train() or load() first.")
        X_3d = X.reshape(-1, config.LSTM_TIMESTEPS, self.n_features)
        return self.model.predict(X_3d, verbose=0)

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

    # ── PERSIST ──────────────────────────────────────────────────────────────
    def save(self) -> None:
        path = (config.LSTM_MODEL_CICIDS
                if self.dataset == "CIC-IDS2017"
                else config.LSTM_MODEL_NSLKDD)
        self.model.save(path)
        log.info(f"[LSTMModel] Saved → {path}")

    @classmethod
    def load(
        cls,
        n_features:  int,
        n_classes:   int,
        dataset:     str = "CIC-IDS2017",
        class_names: List[str] = None,
    ) -> "LSTMModel":
        (_, _, load_model_fn, *_) = _import_tf()
        path = (config.LSTM_MODEL_CICIDS
                if dataset == "CIC-IDS2017"
                else config.LSTM_MODEL_NSLKDD)
        if not os.path.exists(path):
            raise FileNotFoundError(f"LSTM model not found: {path}")
        obj          = cls(n_features=n_features, n_classes=n_classes,
                           dataset=dataset, class_names=class_names)
        obj.model    = load_model_fn(path)
        obj._trained = True
        log.info(f"[LSTMModel] Loaded ← {path}")
        return obj
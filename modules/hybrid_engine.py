"""
modules/hybrid_engine.py
─────────────────────────
Hybrid Decision Engine — fuses ML (RF+LR) and DL (LSTM) predictions.
Now also stores individual RF, LR, LSTM confidences for dashboard display.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

import config
from utils.logger  import get_logger
from utils.helpers import compute_risk_score, risk_band, generate_attack_id, class_label_to_display

log = get_logger(__name__)


class HybridEngine:
    def __init__(self, ml_model, dl_model, class_names: List[str]):
        self.ml          = ml_model
        self.dl          = dl_model
        self.class_names = class_names
        self._benign_idx = 0
        if "BENIGN" in class_names:
            self._benign_idx = class_names.index("BENIGN")

    def run(self, X: np.ndarray, meta_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        log.info(f"[HybridEngine] Running on {X.shape[0]} samples ...")

        # ── Individual model probabilities ───────────────────────────────
        rf_proba = self.ml.rf.predict_proba(X)        # RF alone
        lr_proba = self.ml.lr.predict_proba(X)        # LR alone
        ml_proba = (self.ml.RF_WEIGHT * rf_proba
                    + self.ml.LR_WEIGHT * lr_proba)   # ML ensemble
        dl_proba = self.dl.predict_proba(X)            # LSTM

        ml_proba, dl_proba = self._align_proba(ml_proba, dl_proba)
        rf_proba, _        = self._align_proba(rf_proba, dl_proba)
        lr_proba, _        = self._align_proba(lr_proba, dl_proba)

        fused_proba    = config.ML_WEIGHT * ml_proba + config.DL_WEIGHT * dl_proba
        pred_class_idx = np.argmax(fused_proba, axis=1)

        # ── Per-model malicious confidence ───────────────────────────────
        rf_mal  = 1.0 - rf_proba[:, self._benign_idx]
        lr_mal  = 1.0 - lr_proba[:, self._benign_idx]
        ml_mal  = 1.0 - ml_proba[:, self._benign_idx]
        dl_mal  = 1.0 - dl_proba[:, self._benign_idx]
        fused_m = 1.0 - fused_proba[:, self._benign_idx]

        risk_scores = np.array([
            compute_risk_score(float(ml_mal[i]), float(dl_mal[i]),
                               config.ML_WEIGHT, config.DL_WEIGHT)
            for i in range(X.shape[0])
        ])

        records = []
        for i in range(X.shape[0]):
            cls_idx   = int(pred_class_idx[i])
            cls_label = (self.class_names[cls_idx]
                         if cls_idx < len(self.class_names) else "UNKNOWN")
            score   = int(risk_scores[i])
            severity = risk_band(score)
            display  = class_label_to_display(cls_label)
            conf_val = float(fused_m[i])
            conf_lbl = ("High"   if conf_val >= 0.65
                        else "Medium" if conf_val >= 0.35
                        else "Low"    if cls_label != "BENIGN"
                        else "Benign")

            records.append({
                "attack_id":        generate_attack_id(i),
                "timestamp":        (meta_df.iloc[i]["Timestamp"]
                                     if meta_df is not None and "Timestamp" in meta_df.columns
                                     else self._fake_ts(i)),
                "src_ip":           (meta_df.iloc[i]["Source IP"]
                                     if meta_df is not None and "Source IP" in meta_df.columns
                                     else self._fake_ip(i, "src")),
                "dst_ip":           (meta_df.iloc[i]["Destination IP"]
                                     if meta_df is not None and "Destination IP" in meta_df.columns
                                     else self._fake_ip(i, "dst")),
                "attack_type":      display["short"],
                "attack_class":     cls_label,
                "confidence_label": conf_lbl,
                # ── All three model confidences stored ──────────────────
                "confidence_ml":    round(float(ml_mal[i]),  3),
                "confidence_dl":    round(float(dl_mal[i]),  3),
                "confidence_rf":    round(float(rf_mal[i]),  3),
                "confidence_lr":    round(float(lr_mal[i]),  3),
                # ────────────────────────────────────────────────────────
                "risk_score":       score,
                "severity":         severity,
                "color":            display["color"],
                "badge_class":      display["badge"],
            })

        df = pd.DataFrame(records)
        log.info(f"[HybridEngine] Done. Severity: {df['severity'].value_counts().to_dict()}")
        return df

    def predict_one(self, x: np.ndarray) -> Dict:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self.run(x).iloc[0].to_dict()

    def summary(self, results_df: pd.DataFrame) -> Dict:
        total     = len(results_df)
        high_risk = int((results_df["severity"].isin(["HIGH","CRITICAL"])).sum())
        malicious = int((results_df["attack_class"] != "BENIGN").sum())
        benign    = total - malicious
        avg_risk  = float(results_df["risk_score"].mean())
        per_type  = results_df["attack_class"].value_counts().to_dict()
        per_sev   = results_df["severity"].value_counts().to_dict()
        return {
            "total_alerts": total, "high_risk": high_risk,
            "malicious": malicious, "benign": benign,
            "avg_risk_score": round(avg_risk, 1),
            "malicious_pct": round(malicious / total * 100, 1) if total else 0,
            "per_attack_type": per_type, "per_severity": per_sev,
        }

    @staticmethod
    def _align_proba(ml_p, dl_p):
        if ml_p.shape[1] == dl_p.shape[1]:
            return ml_p, dl_p
        n = min(ml_p.shape[1], dl_p.shape[1])
        return ml_p[:, :n], dl_p[:, :n]

    @staticmethod
    def _fake_ts(i):
        base = pd.Timestamp("2024-01-20 09:00:00")
        return (base + pd.Timedelta(minutes=i * 3)).strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _fake_ip(i, kind):
        rng = np.random.default_rng(i + (0 if kind == "src" else 1000))
        return ".".join([str(rng.integers(100, 200)) for _ in range(4)])
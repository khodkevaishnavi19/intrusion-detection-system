"""
modules/risk_scorer.py
───────────────────────
Standalone risk scoring utilities.
"""

import numpy as np
import pandas as pd
from typing import Dict, List

import config
from utils.helpers import risk_band, class_label_to_display
from utils.logger  import get_logger

log = get_logger(__name__)


class RiskScorer:
    SEVERITY_BONUS: Dict[str, int] = {
        "DoS":          10,
        "DoS Hulk":     10,
        "DoS GoldenEye":10,
        "DoS slowloris":10,
        "DoS Slowhttptest":10,
        "DDoS":         10,
        "Heartbleed":   15,
        "Bot":          12,
        "Infiltration": 12,
        "U2R":          10,
        "R2L":           8,
        "PortScan":      5,
        "Probe":         5,
        "FTP-Patator":   5,
        "SSH-Patator":   5,
        "Web Attack":    6,
        "BENIGN":      -20,
    }

    def __init__(self):
        self.bands = config.RISK_BANDS

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        scores = []
        for _, row in df.iterrows():
            base  = int(round(
                (row.get("confidence_ml", 0.5) * config.ML_WEIGHT
                 + row.get("confidence_dl", 0.5) * config.DL_WEIGHT) * 100
            ))
            bonus = self.SEVERITY_BONUS.get(row.get("attack_class", "UNKNOWN"), 0)
            score = max(0, min(100, base + bonus))
            scores.append(score)
        df["risk_score"] = scores
        df["severity"]   = df["risk_score"].apply(risk_band)
        return df

    def score_one(self, ml_conf: float, dl_conf: float,
                  attack_class: str = "UNKNOWN") -> Dict:
        base  = int(round((ml_conf * config.ML_WEIGHT
                           + dl_conf * config.DL_WEIGHT) * 100))
        bonus = self.SEVERITY_BONUS.get(attack_class, 0)
        score = max(0, min(100, base + bonus))
        return {"risk_score": score, "severity": risk_band(score)}

    def dashboard_stats(self, df: pd.DataFrame) -> Dict:
        total = len(df)
        if total == 0:
            return self._empty_stats()

        high      = int(df["severity"].isin(["HIGH", "CRITICAL"]).sum())
        malicious = int((df["attack_class"] != "BENIGN").sum())
        benign    = total - malicious

        # ── FIXED: system risk score weighted toward malicious flows ──────
        # Old: simple average dragged down by benign rows
        # New: 70% weight on malicious avg + 30% on overall avg
        mal_df    = df[df["attack_class"] != "BENIGN"]
        ben_df    = df[df["attack_class"] == "BENIGN"]

        mal_avg   = float(mal_df["risk_score"].mean()) if len(mal_df) > 0 else 0.0
        overall   = float(df["risk_score"].mean())

        # Blend: if lots of attacks exist, show a meaningful high score
        mal_ratio = malicious / total
        sys_risk  = int(round(mal_avg * 0.75 + overall * 0.25))
        # Apply a floor based on how many malicious flows exist
        floor     = int(mal_ratio * 60)   # e.g. 40% malicious → floor of 24
        sys_risk  = max(sys_risk, floor)
        sys_risk  = min(100, sys_risk)

        sev_counts  = df["severity"].value_counts().to_dict()
        type_counts = df["attack_class"].value_counts().to_dict()

        suspect = int(df[
            (df["severity"] == "MEDIUM") & (df["attack_class"] != "BENIGN")
        ].shape[0])
        mal_pure = max(0, malicious - suspect)

        donut = {
            "labels": ["Malicious", "Benign", "Suspect"],
            "values": [mal_pure, benign, suspect],
            "colors": ["#ff3355", "#00aaff", "#ffa500"],
        }

        recent_cols = ["attack_id", "timestamp", "src_ip", "dst_ip",
                       "attack_type", "confidence_label", "risk_score",
                       "severity", "badge_class", "color"]
        avail_cols  = [c for c in recent_cols if c in df.columns]
        recent_recs = (df.sort_values("risk_score", ascending=False)
                         .head(200)[avail_cols]
                         .to_dict(orient="records"))

        return {
            "system_risk_score": sys_risk,
            "total_alerts":      total,
            "high_risk":         high,
            "malicious_pct":     round(malicious / total * 100, 1),
            "benign_pct":        round(benign    / total * 100, 1),
            "suspect_pct":       round(suspect   / total * 100, 1),
            "severity_counts":   sev_counts,
            "attack_type_counts": type_counts,
            "donut_data":        donut,
            "recent_alerts":     recent_recs,
        }

    @staticmethod
    def _empty_stats() -> Dict:
        return {
            "system_risk_score": 0, "total_alerts": 0, "high_risk": 0,
            "malicious_pct": 0, "benign_pct": 0, "suspect_pct": 0,
            "severity_counts": {}, "attack_type_counts": {},
            "donut_data": {"labels": [], "values": [], "colors": []},
            "recent_alerts": [],
        }
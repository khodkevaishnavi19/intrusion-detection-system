"""
utils/helpers.py — Utility helpers used across modules.
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List


def ensure_dirs(*paths: str) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


def get_timestamp() -> str:
    """Return current UTC timestamp as string."""
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def compute_risk_score(ml_conf: float, dl_conf: float,
                       ml_weight: float = 0.55, dl_weight: float = 0.45) -> int:
    """
    Fuse ML and DL confidence values into a 0-100 risk score.

    Args:
        ml_conf:   ML ensemble probability for malicious class  [0, 1]
        dl_conf:   LSTM probability for malicious class          [0, 1]
        ml_weight: Weight applied to ML confidence
        dl_weight: Weight applied to DL confidence

    Returns:
        Integer risk score 0-100
    """
    fused = ml_weight * ml_conf + dl_weight * dl_conf
    return int(round(fused * 100))


def risk_band(score: int) -> str:
    """Map numeric risk score to severity label."""
    if score >= 85:
        return "CRITICAL"
    elif score >= 65:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"


def generate_attack_id(row_index: int, prefix: str = "A") -> str:
    """Generate a deterministic attack ID from row index."""
    return f"{prefix}{1000 + row_index}"


def df_to_records(df: pd.DataFrame, max_rows: int = 200) -> List[Dict[str, Any]]:
    """Convert a DataFrame to a list of JSON-serialisable dicts."""
    return df.head(max_rows).replace({np.nan: None}).to_dict(orient="records")


def safe_json(obj: Any) -> Any:
    """Recursively convert numpy types to Python native for JSON serialisation."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_json(i) for i in obj]
    return obj


def shap_to_chart_data(shap_values: np.ndarray,
                       feature_names: List[str],
                       top_n: int = 12) -> Dict[str, Any]:
    """
    Convert SHAP values array into Chart.js-ready data dict.

    Args:
        shap_values:   1-D array of SHAP values for a single prediction
        feature_names: Matching feature names
        top_n:         Number of top features to return

    Returns:
        dict with keys 'labels', 'attack_vals', 'benign_vals'
    """
    importance = np.abs(shap_values)
    top_idx = np.argsort(importance)[::-1][:top_n]

    labels = [feature_names[i] for i in top_idx]
    attack_vals = [float(shap_values[i]) for i in top_idx]
    benign_vals = [-float(shap_values[i]) * 0.6 for i in top_idx]   # approximate inverse

    return {"labels": labels, "attack_vals": attack_vals, "benign_vals": benign_vals}


def class_label_to_display(label: str) -> Dict[str, str]:
    """Return display metadata for a given attack class label."""
    meta = {
        "BENIGN":   {"color": "#00aaff",  "badge": "benign",   "short": "Benign"},
        "DoS":      {"color": "#ff3355",  "badge": "high",     "short": "DoS Hulk"},
        "DDoS":     {"color": "#ff3355",  "badge": "high",     "short": "DDoS"},
        "PortScan": {"color": "#ffa500",  "badge": "medium",   "short": "PortScan"},
        "Probe":    {"color": "#ffa500",  "badge": "medium",   "short": "Probe"},
        "Bot":      {"color": "#ff3355",  "badge": "high",     "short": "Bot"},
        "Infiltration": {"color": "#ff3355", "badge": "high",  "short": "Infiltration"},
        "Web Attack": {"color": "#ffa500", "badge": "medium",  "short": "Web Attack"},
        "FTP-Patator": {"color": "#ffa500","badge": "medium",  "short": "FTP Brute"},
        "SSH-Patator": {"color": "#ffa500","badge": "medium",  "short": "SSH Brute"},
        "Heartbleed": {"color": "#ff3355","badge": "high",     "short": "Heartbleed"},
        "R2L":      {"color": "#ffa500",  "badge": "medium",   "short": "R2L"},
        "U2R":      {"color": "#ff3355",  "badge": "high",     "short": "U2R"},
    }
    return meta.get(label, {"color": "#7a9cc8", "badge": "medium", "short": label})

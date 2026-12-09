"""
modules/explainer.py
─────────────────────
SHAP-based explainability for both ML (TreeExplainer for RF) and
DL (KernelExplainer for LSTM).

Produces:
  - Local explanation for a single prediction (waterfall / bar)
  - Global summary plot (beeswarm)
  - JSON-serialisable data for Chart.js frontend bars

Usage:
    from modules.explainer import Explainer
    exp = Explainer(ml_model.rf, feature_names, dataset="CIC-IDS2017")
    chart_data = exp.explain_local(x_row, attack_id="A1024")
    exp.explain_global(X_sample, save=True)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend
import matplotlib.pyplot as plt
from typing import Dict, List, Optional

import config
from utils.logger  import get_logger
from utils.helpers import shap_to_chart_data

log = get_logger(__name__)


class Explainer:
    """
    Wrapper around SHAP explainers for the Hybrid IDS.

    Parameters
    ----------
    rf_model      : fitted RandomForestClassifier
    feature_names : list of feature name strings
    dataset       : "CIC-IDS2017" or "NSL-KDD"
    background_X  : small sample of training data for KernelExplainer baseline
    class_names   : class label list
    benign_idx    : index of BENIGN class in label encoder
    """

    def __init__(
        self,
        rf_model,
        feature_names:  List[str],
        dataset:        str        = "CIC-IDS2017",
        background_X:   Optional[np.ndarray] = None,
        class_names:    List[str]  = None,
        benign_idx:     int        = 0,
    ):
        import shap
        self.shap       = shap
        self.rf         = rf_model
        self.feat_names = feature_names
        self.dataset    = dataset
        self.class_names = class_names or []
        self.benign_idx = benign_idx

        os.makedirs(config.SHAP_PLOTS_DIR, exist_ok=True)

        # Build TreeExplainer for RF (fast, exact)
        log.info("[Explainer] Building TreeExplainer for RandomForest ...")
        self._tree_exp = shap.TreeExplainer(
            rf_model,
            feature_perturbation="interventional",
        )
        log.info("[Explainer] TreeExplainer ready.")

        # KernelExplainer for LSTM (lazy-init when first needed)
        self._kernel_exp     = None
        self._background_X   = background_X

    # ── LOCAL EXPLANATION ─────────────────────────────────────────────────
    def explain_local(
        self,
        x:         np.ndarray,   # 1-D or (1, n_features)
        attack_id: str = "A1000",
        top_n:     int = 12,
        save_plot: bool = True,
    ) -> Dict:
        """
        Compute SHAP values for a single sample and return Chart.js data.

        Returns dict with keys:
            labels, attack_vals, benign_vals, base_value, attack_id
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        shap_vals = self._tree_exp.shap_values(x)   # list of arrays or 3D array

        # For multiclass RF, shap_vals is a list of (1, n_feat) arrays
        # We want the "malicious" class (highest non-benign class)
        if isinstance(shap_vals, list):
            # Use the class with highest absolute sum (most explanatory)
            non_benign = [i for i in range(len(shap_vals)) if i != self.benign_idx]
            if non_benign:
                target_class = max(
                    non_benign,
                    key=lambda c: np.abs(shap_vals[c]).sum()
                )
            else:
                target_class = 0
            sv = shap_vals[target_class][0]          # (n_features,)
        elif shap_vals.ndim == 3:
            sv = shap_vals[0, :, 1] if shap_vals.shape[2] >= 2 else shap_vals[0, :, 0]
        else:
            sv = shap_vals[0]

        chart_data = shap_to_chart_data(sv, self.feat_names, top_n=top_n)
        chart_data["attack_id"]  = attack_id
        chart_data["base_value"] = float(self._tree_exp.expected_value[0]
                                         if isinstance(self._tree_exp.expected_value, (list, np.ndarray))
                                         else self._tree_exp.expected_value)

        if save_plot:
            self._save_local_bar(sv, attack_id, top_n)

        return chart_data

    # ── GLOBAL EXPLANATION ────────────────────────────────────────────────
    def explain_global(
        self,
        X_sample:    np.ndarray,
        max_samples: int  = 500,
        save:        bool = True,
    ) -> None:
        """
        Generate and save a global SHAP summary (beeswarm) plot.

        Args:
            X_sample   : 2-D numpy array (use a representative subset)
            max_samples: cap samples for speed
            save       : save PNG to SHAP_PLOTS_DIR
        """
        X_sub = X_sample[:max_samples]
        log.info(f"[Explainer] Computing global SHAP values on {len(X_sub)} samples ...")

        shap_vals = self._tree_exp.shap_values(X_sub)

        # For multiclass pick the "malicious-most" class
        if isinstance(shap_vals, list):
            non_benign = [i for i in range(len(shap_vals)) if i != self.benign_idx]
            target = non_benign[0] if non_benign else 0
            sv_global = shap_vals[target]
        elif shap_vals.ndim == 3:
            sv_global = shap_vals[:, :, 1]
        else:
            sv_global = shap_vals

        if save:
            out_path = os.path.join(config.SHAP_PLOTS_DIR, "shap_global_summary.png")
            plt.figure(figsize=(10, 7))
            self.shap.summary_plot(
                sv_global, X_sub,
                feature_names=self.feat_names,
                show=False,
                plot_type="dot",
                color_bar=True,
            )
            plt.tight_layout()
            plt.savefig(out_path, dpi=120, bbox_inches="tight",
                        facecolor="#0a0e1a")
            plt.close()
            log.info(f"[Explainer] Global SHAP plot saved → {out_path}")

    # ── SAVE LOCAL BAR PLOT ───────────────────────────────────────────────
    def _save_local_bar(
        self,
        shap_vals:  np.ndarray,
        attack_id:  str,
        top_n:      int = 12,
    ) -> None:
        """Save a horizontal bar SHAP plot for a single prediction."""
        importance = np.abs(shap_vals)
        top_idx    = np.argsort(importance)[::-1][:top_n]
        top_feats  = [self.feat_names[i] for i in top_idx]
        top_vals   = [float(shap_vals[i]) for i in top_idx]

        colors = ["#ff3355" if v > 0 else "#00aaff" for v in top_vals]

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")

        y_pos = np.arange(len(top_feats))
        ax.barh(y_pos, top_vals, color=colors, edgecolor="none", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_feats, color="#7a9cc8", fontsize=8)
        ax.set_xlabel("SHAP Value", color="#7a9cc8", fontsize=9)
        ax.set_title(f"SHAP — {attack_id}", color="#e0eaff", fontsize=10)
        ax.axvline(0, color="#3d5a80", linewidth=0.8)
        ax.tick_params(colors="#7a9cc8")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2d45")

        plt.tight_layout()
        out_path = os.path.join(config.SHAP_PLOTS_DIR, f"shap_{attack_id}.png")
        plt.savefig(out_path, dpi=100, bbox_inches="tight", facecolor="#111827")
        plt.close()

    # ── FEATURE RANKING ───────────────────────────────────────────────────
    def top_features(
        self,
        X_sample:    np.ndarray,
        top_n:       int = 10,
    ) -> List[Dict]:
        """Return top N globally important features as list of dicts."""
        shap_vals = self._tree_exp.shap_values(X_sample[:200])
        if isinstance(shap_vals, list):
            non_benign = [i for i in range(len(shap_vals)) if i != self.benign_idx]
            sv = shap_vals[non_benign[0]] if non_benign else shap_vals[0]
        elif shap_vals.ndim == 3:
            sv = shap_vals[:, :, 1]
        else:
            sv = shap_vals

        mean_abs = np.abs(sv).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:top_n]
        return [
            {"feature": self.feat_names[i], "importance": float(mean_abs[i])}
            for i in top_idx
        ]

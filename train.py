"""
train.py — End-to-end training script for Hybrid IDS.

Run:
    python train.py --dataset CIC-IDS2017
    python train.py --dataset NSL-KDD
"""

import argparse
import os
import json
import numpy as np
from sklearn.model_selection import train_test_split

import config
from modules.preprocessor     import Preprocessor
from modules.feature_selector import FeatureSelector
from modules.ml_model         import MLEnsemble
from modules.dl_model         import LSTMModel
from modules.explainer        import Explainer
from utils.logger             import get_logger

log = get_logger("train")

MAX_TRAIN_SAMPLES = 300_000
MAX_TEST_SAMPLES  =  60_000


def _safe_stratified_split(X, y, test_size, random_state):
    """
    Stratified split that falls back to non-stratified if any class
    has fewer than 2 samples (which would crash StratifiedShuffleSplit).
    """
    unique, counts = np.unique(y, return_counts=True)
    if min(counts) < 2:
        log.warning("  Some classes have < 2 samples — using non-stratified split.")
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state)
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


def main(dataset: str = "CIC-IDS2017", skip_smote: bool = False):
    os.makedirs(config.MODELS_DIR,    exist_ok=True)
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)

    log.info("=" * 60)
    log.info(f"  HYBRID IDS TRAINING PIPELINE — {dataset}")
    log.info("=" * 60)

    # ── STEP 1: Preprocess ────────────────────────────────────────────────
    log.info("\n[1/6] PREPROCESSING")
    log.info("  Note: SMOTE disabled — dataset too large or too sparse.")

    pp = Preprocessor(dataset=dataset)
    X_train, X_test, y_train, y_test = pp.run(apply_smote=False)
    class_names   = pp.class_names
    feature_names = pp.feature_names
    n_classes     = len(class_names)

    log.info(f"  Classes ({n_classes}): {class_names}")
    log.info(f"  Raw train size: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")

    # ── CAP training samples ──────────────────────────────────────────────
    if X_train.shape[0] > MAX_TRAIN_SAMPLES:
        log.info(f"  Capping train set to {MAX_TRAIN_SAMPLES:,} samples ...")
        _, X_train, _, y_train = _safe_stratified_split(
            X_train, y_train,
            test_size=MAX_TRAIN_SAMPLES,
            random_state=config.RANDOM_STATE,
        )
        log.info(f"  Capped train size: {X_train.shape[0]:,}")

    if X_test.shape[0] > MAX_TEST_SAMPLES:
        log.info(f"  Capping test set to {MAX_TEST_SAMPLES:,} samples ...")
        _, X_test, _, y_test = _safe_stratified_split(
            X_test, y_test,
            test_size=MAX_TEST_SAMPLES,
            random_state=config.RANDOM_STATE,
        )

    # ── Drop classes with < 2 samples from train (they break val split) ──
    unique, counts = np.unique(y_train, return_counts=True)
    tiny_classes   = set(unique[counts < 2])
    if tiny_classes:
        log.warning(f"  Dropping {len(tiny_classes)} class(es) with < 2 train samples: "
                    f"{[class_names[i] for i in tiny_classes]}")
        mask   = ~np.isin(y_train, list(tiny_classes))
        X_train, y_train = X_train[mask], y_train[mask]

    # ── STEP 2: Feature Selection ─────────────────────────────────────────
    log.info("\n[2/6] FEATURE SELECTION")
    fs = FeatureSelector(dataset=dataset, n_features=config.N_TOP_FEATURES)
    X_train_sel, X_test_sel = fs.fit_transform(
        X_train, y_train, X_test, feature_names=feature_names
    )
    sel_names  = fs.selected_feature_names
    n_features = len(sel_names)
    log.info(f"  Selected {n_features} features")

    # ── STEP 3: ML Training ───────────────────────────────────────────────
    log.info("\n[3/6] ML ENSEMBLE TRAINING (RF + LR)")
    ml = MLEnsemble(dataset=dataset, class_names=class_names)
    ml.train(X_train_sel, y_train)
    ml_report = ml.evaluate(X_test_sel, y_test)
    log.info(f"  ML Ensemble Accuracy: {ml_report['ensemble_accuracy']:.4f}")
    log.info(f"  RF Accuracy:          {ml_report['rf_accuracy']:.4f}")
    log.info(f"  LR Accuracy:          {ml_report['lr_accuracy']:.4f}")

    # ── STEP 4: LSTM Training ─────────────────────────────────────────────
    log.info("\n[4/6] LSTM TRAINING")

    # Val split — non-stratified to avoid issues with rare classes
    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_train_sel, y_train,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        # No stratify — avoids crash when rare classes have 1 sample after cap
    )

    lstm = LSTMModel(
        n_features=n_features,
        n_classes=n_classes,
        dataset=dataset,
        class_names=class_names,
    )
    lstm.train(X_tr2, y_tr2, X_val=X_val, y_val=y_val)
    lstm_report = lstm.evaluate(X_test_sel, y_test)
    log.info(f"  LSTM Accuracy: {lstm_report['lstm_accuracy']:.4f}")

    # ── STEP 5: Save metadata ─────────────────────────────────────────────
    log.info("\n[5/6] SAVING METADATA")
    meta = {
        "dataset":       dataset,
        "n_classes":     n_classes,
        "n_features":    n_features,
        "class_names":   class_names,
        "feature_names": sel_names,
        "ml_accuracy":   ml_report["ensemble_accuracy"],
        "rf_accuracy":   ml_report["rf_accuracy"],
        "lr_accuracy":   ml_report["lr_accuracy"],
        "lstm_accuracy": lstm_report["lstm_accuracy"],
    }
    meta_path = os.path.join(
        config.MODELS_DIR,
        f"meta_{dataset.lower().replace('-','')}.json"
    )
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"  Metadata → {meta_path}")

    # ── STEP 6: SHAP Global Summary ───────────────────────────────────────
    log.info("\n[6/6] SHAP GLOBAL SUMMARY")
    benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else 0
    exp = Explainer(
        rf_model=ml.rf,
        feature_names=sel_names,
        dataset=dataset,
        background_X=X_test_sel[:100],
        class_names=class_names,
        benign_idx=benign_idx,
    )
    exp.explain_global(X_test_sel[:500], save=True)
    log.info("  SHAP global summary saved.")

    log.info("\n" + "=" * 60)
    log.info("  TRAINING COMPLETE!")
    log.info(f"  ML Accuracy  : {ml_report['ensemble_accuracy']*100:.2f}%")
    log.info(f"  LSTM Accuracy: {lstm_report['lstm_accuracy']*100:.2f}%")
    log.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid IDS models")
    parser.add_argument(
        "--dataset", type=str, default="CIC-IDS2017",
        choices=["CIC-IDS2017", "NSL-KDD"],
    )
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()
    main(dataset=args.dataset, skip_smote=args.no_smote)
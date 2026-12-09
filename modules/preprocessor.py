"""
modules/preprocessor.py
────────────────────────
Handles all data loading, cleaning, encoding, balancing, and scaling for
both CIC-IDS2017 and NSL-KDD datasets.
"""

import os
import glob
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Optional

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

import config
from utils.logger import get_logger

log = get_logger(__name__)


class Preprocessor:
    """Unified preprocessor for CIC-IDS2017 and NSL-KDD."""

    def __init__(self, dataset: str = "CIC-IDS2017"):
        assert dataset in config.SUPPORTED_DATASETS
        self.dataset  = dataset
        self.scaler   = MinMaxScaler()
        self.le       = LabelEncoder()
        self._fitted  = False

        os.makedirs(config.PROCESSED_DIR, exist_ok=True)
        os.makedirs(config.MODELS_DIR,    exist_ok=True)

    # ── PUBLIC ENTRY POINT ───────────────────────────────────────────────────
    def run(
        self,
        save_processed: bool = True,
        apply_smote:    bool = False,   # disabled by default — use train.py cap instead
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        log.info(f"[Preprocessor] Starting pipeline for {self.dataset}")

        df = self._load()
        log.info(f"  Loaded {len(df):,} rows, {df.shape[1]} cols")

        df = self._clean(df)
        log.info(f"  After cleaning: {len(df):,} rows")

        df = self._encode_labels(df)
        df = self._drop_irrelevant(df)

        feature_cols = [c for c in df.columns if c != "label_encoded"]
        X = df[feature_cols].values.astype(np.float32)
        y = df["label_encoded"].values.astype(np.int32)
        X = self.scaler.fit_transform(X)
        self._feature_names = feature_cols
        self._fitted = True

        if save_processed:
            out_path = (config.CICIDS_PROCESSED
                        if self.dataset == "CIC-IDS2017"
                        else config.NSLKDD_PROCESSED)
            processed_df = pd.DataFrame(X, columns=feature_cols)
            processed_df["label_encoded"] = y
            processed_df.to_csv(out_path, index=False)
            log.info(f"  Saved processed CSV → {out_path}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y,
        )
        log.info(f"  Train: {X_train.shape}, Test: {X_test.shape}")

        # SMOTE disabled — CIC-IDS2017 produces 27M rows after oversampling (OOM)
        # NSL-KDD has classes with < 6 samples which breaks SMOTE
        # Handled via stratified capping in train.py instead
        if apply_smote:
            X_train, y_train = self._apply_smote(X_train, y_train)

        self._save_scaler()
        log.info("[Preprocessor] Pipeline complete.")
        return X_train, X_test, y_train, y_test

    # ── LOAD ─────────────────────────────────────────────────────────────────
    def _load(self) -> pd.DataFrame:
        if self.dataset == "CIC-IDS2017":
            return self._load_cicids()
        return self._load_nslkdd()

    def _load_cicids(self) -> pd.DataFrame:
        pattern = os.path.join(config.CICIDS_RAW_DIR, "*.csv")
        files   = glob.glob(pattern)
        if not files:
            raise FileNotFoundError(
                f"No CSV files found in {config.CICIDS_RAW_DIR}. "
                "Download CIC-IDS2017 and place CSVs there."
            )
        dfs = []
        for f in sorted(files):
            log.info(f"  Reading {os.path.basename(f)} ...")
            dfs.append(pd.read_csv(f, encoding="utf-8", low_memory=False))
        df = pd.concat(dfs, ignore_index=True)
        df.columns = [c.strip() for c in df.columns]
        return df

    def _load_nslkdd(self) -> pd.DataFrame:
        train_file = os.path.join(config.NSLKDD_RAW_DIR, "KDDTrain+.txt")
        test_file  = os.path.join(config.NSLKDD_RAW_DIR, "KDDTest+.txt")
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"KDDTrain+.txt not found in {config.NSLKDD_RAW_DIR}.")
        dfs = []
        for f in [train_file, test_file]:
            if os.path.exists(f):
                dfs.append(pd.read_csv(f, header=None, names=config.NSLKDD_COLUMNS))
        return pd.concat(dfs, ignore_index=True)

    # ── CLEAN ─────────────────────────────────────────────────────────────────
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.dropna(axis=1, how="all")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        thresh = int(df.shape[1] * 0.5)
        df = df.dropna(thresh=thresh)

        # Use pandas-3.0-safe assignment instead of inplace fillna
        for col in df.columns:
            if df[col].dtype == object:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val[0])
            else:
                df[col] = df[col].fillna(df[col].median())

        return df.reset_index(drop=True)

    # ── LABEL ENCODING ────────────────────────────────────────────────────────
    def _encode_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.dataset == "CIC-IDS2017":
            label_col = " Label" if " Label" in df.columns else "Label"
            if label_col not in df.columns:
                matches   = [c for c in df.columns if c.strip().lower() == "label"]
                label_col = matches[0] if matches else df.columns[-1]
            df.rename(columns={label_col: "Label"}, inplace=True)
            df["Label"] = df["Label"].str.strip()
            # Normalise web attack variants
            web_attack_map = {
                "Web Attack \x96 Brute Force":    "Web Attack",
                "Web Attack \x96 XSS":            "Web Attack",
                "Web Attack \x96 Sql Injection":  "Web Attack",
                "Web Attack  Brute Force":         "Web Attack",
                "Web Attack  XSS":                 "Web Attack",
                "Web Attack  Sql Injection":       "Web Attack",
                "Web Attack \ufffd Brute Force":   "Web Attack",
                "Web Attack \ufffd XSS":           "Web Attack",
                "Web Attack \ufffd Sql Injection": "Web Attack",
            }
            df["Label"] = df["Label"].replace(web_attack_map)
        else:
            df["label"] = df["label"].str.strip().str.lower()
            df["Label"] = df["label"].map(
                lambda x: config.NSLKDD_ATTACK_MAP.get(x, "OTHER")
            )
            df.drop(columns=["label", "difficulty_level"], errors="ignore", inplace=True)

        self.le.fit(df["Label"].unique())
        df["label_encoded"]  = self.le.transform(df["Label"])
        self._class_names    = list(self.le.classes_)
        log.info(f"  Classes: {self._class_names}")

        le_path = (os.path.join(config.MODELS_DIR, "le_cicids.joblib")
                   if self.dataset == "CIC-IDS2017"
                   else os.path.join(config.MODELS_DIR, "le_nslkdd.joblib"))
        joblib.dump(self.le, le_path)
        return df

    # ── DROP IRRELEVANT ───────────────────────────────────────────────────────
    def _drop_irrelevant(self, df: pd.DataFrame) -> pd.DataFrame:
        extra_drops = [
            "Label", "Flow ID", "Source IP", "Source Port",
            "Destination IP", "Destination Port", "Timestamp",
            "src_ip", "dst_ip", "src_port", "dst_port", "timestamp",
        ]
        df = df.drop(columns=[c for c in extra_drops if c in df.columns], errors="ignore")

        cat_cols = [c for c in df.select_dtypes(include=["object"]).columns
                    if c != "label_encoded"]
        if cat_cols:
            log.info(f"  One-hot encoding: {cat_cols}")
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

        return df

    # ── SMOTE (optional) ──────────────────────────────────────────────────────
    def _apply_smote(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            log.warning("  imbalanced-learn not installed, skipping SMOTE.")
            return X_train, y_train

        unique, counts = np.unique(y_train, return_counts=True)
        log.info(f"  Pre-SMOTE class distribution: {dict(zip(unique, counts))}")
        min_count = min(counts)
        if min_count < 6:
            log.warning("  Skipping SMOTE: some classes have < 6 samples.")
            return X_train, y_train

        try:
            sm = SMOTE(random_state=config.RANDOM_STATE,
                       k_neighbors=min(5, min_count - 1))
            X_res, y_res = sm.fit_resample(X_train, y_train)
            unique2, counts2 = np.unique(y_res, return_counts=True)
            log.info(f"  Post-SMOTE: {dict(zip(unique2, counts2))}")
            return X_res, y_res
        except Exception as e:
            log.warning(f"  SMOTE failed ({e}), skipping.")
            return X_train, y_train

    # ── PERSIST SCALER ────────────────────────────────────────────────────────
    def _save_scaler(self) -> None:
        path = (config.SCALER_CICIDS
                if self.dataset == "CIC-IDS2017"
                else config.SCALER_NSLKDD)
        joblib.dump(self.scaler, path)
        log.info(f"  Scaler saved → {path}")

    # ── PROPERTIES ───────────────────────────────────────────────────────────
    @property
    def feature_names(self):
        if not self._fitted:
            raise RuntimeError("Call run() first.")
        return self._feature_names

    @property
    def class_names(self):
        if not self._fitted:
            raise RuntimeError("Call run() first.")
        return self._class_names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call run() before transform().")
        df = self._clean(df.copy())
        df = self._drop_irrelevant(df)
        for col in self._feature_names:
            if col not in df.columns:
                df[col] = 0.0
        X = df[self._feature_names].values.astype(np.float32)
        return self.scaler.transform(X)
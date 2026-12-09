"""
config.py — Central configuration for Hybrid IDS project.
All paths, hyperparameters, and constants are defined here.
"""

import os

# ── PROJECT ROOT ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── DATA PATHS ────────────────────────────────────────────────────
DATA_DIR          = os.path.join(BASE_DIR, "data")
RAW_DIR           = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR     = os.path.join(DATA_DIR, "processed")

CICIDS_RAW_DIR    = os.path.join(RAW_DIR, "CIC-IDS2017")
NSLKDD_RAW_DIR    = os.path.join(RAW_DIR, "NSL-KDD")

# Processed file names
CICIDS_PROCESSED  = os.path.join(PROCESSED_DIR, "cicids_processed.csv")
NSLKDD_PROCESSED  = os.path.join(PROCESSED_DIR, "nslkdd_processed.csv")

# ── MODEL PATHS ───────────────────────────────────────────────────
MODELS_DIR        = os.path.join(BASE_DIR, "models")

# CIC-IDS2017 models
RF_MODEL_CICIDS   = os.path.join(MODELS_DIR, "rf_model_cicids.joblib")
LR_MODEL_CICIDS   = os.path.join(MODELS_DIR, "lr_model_cicids.joblib")
LSTM_MODEL_CICIDS = os.path.join(MODELS_DIR, "lstm_model_cicids.keras")
SCALER_CICIDS     = os.path.join(MODELS_DIR, "scaler_cicids.joblib")
SELECTOR_CICIDS   = os.path.join(MODELS_DIR, "selector_cicids.joblib")

# NSL-KDD models
RF_MODEL_NSLKDD   = os.path.join(MODELS_DIR, "rf_model_nslkdd.joblib")
LR_MODEL_NSLKDD   = os.path.join(MODELS_DIR, "lr_model_nslkdd.joblib")
LSTM_MODEL_NSLKDD = os.path.join(MODELS_DIR, "lstm_model_nslkdd.keras")
SCALER_NSLKDD     = os.path.join(MODELS_DIR, "scaler_nslkdd.joblib")
SELECTOR_NSLKDD   = os.path.join(MODELS_DIR, "selector_nslkdd.joblib")

# ── STATIC / OUTPUT PATHS ─────────────────────────────────────────
STATIC_DIR        = os.path.join(BASE_DIR, "static")
SHAP_PLOTS_DIR    = os.path.join(STATIC_DIR, "shap_plots")

# ── PREPROCESSING ─────────────────────────────────────────────────
RANDOM_STATE      = 42
TEST_SIZE         = 0.2
VAL_SIZE          = 0.1           # fraction of train set used as validation

# NSL-KDD column definitions
NSLKDD_COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty_level"
]

# NSL-KDD attack to binary mapping
NSLKDD_ATTACK_MAP = {
    "normal": "BENIGN",
    "neptune": "DoS", "back": "DoS", "land": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

# ── FEATURE SELECTION ─────────────────────────────────────────────
N_TOP_FEATURES    = 20            # features to keep after selection
VARIANCE_THRESH   = 0.01          # variance threshold filter

# ── ML MODELS ────────────────────────────────────────────────────
RF_N_ESTIMATORS   = 200
RF_MAX_DEPTH      = 20
RF_N_JOBS         = -1
LR_MAX_ITER       = 1000
LR_C              = 1.0

# ── DEEP LEARNING ─────────────────────────────────────────────────
LSTM_TIMESTEPS    = 1             # single-step (tabular → 3D reshape)
LSTM_UNITS_1      = 128
LSTM_UNITS_2      = 64
LSTM_DROPOUT      = 0.3
LSTM_EPOCHS       = 30
LSTM_BATCH_SIZE   = 512
LSTM_LEARNING_RATE = 0.001

# ── HYBRID ENGINE ─────────────────────────────────────────────────
# Weights for confidence fusion: RF + LR averaged = ML; fused with LSTM
ML_WEIGHT         = 0.55          # weight given to ML ensemble
DL_WEIGHT         = 0.45          # weight given to LSTM

# Risk score thresholds (0-100)
RISK_BANDS = {
    "CRITICAL": (85, 100),
    "HIGH":     (65, 85),
    "MEDIUM":   (40, 65),
    "LOW":      (0, 40),
}

# ── FLASK ─────────────────────────────────────────────────────────
FLASK_DEBUG       = True
FLASK_PORT        = 5000
FLASK_HOST        = "0.0.0.0"
SECRET_KEY        = "hybrid-ids-secret-2025"

# Max rows to display in dashboard table
MAX_TABLE_ROWS    = 200

# Supported datasets
SUPPORTED_DATASETS = ["CIC-IDS2017", "NSL-KDD"]
DEFAULT_DATASET   = "CIC-IDS2017"

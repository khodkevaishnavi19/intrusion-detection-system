"""
app.py — Flask web application for Hybrid IDS Dashboard.
"""

import os
import io
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, session, send_file

import config
from modules.preprocessor     import Preprocessor
from modules.feature_selector import FeatureSelector
from modules.ml_model         import MLEnsemble
from modules.dl_model         import LSTMModel
from modules.hybrid_engine    import HybridEngine
from modules.risk_scorer      import RiskScorer
from modules.explainer        import Explainer
from utils.logger             import get_logger
from utils.helpers            import safe_json

log = get_logger("app")

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

_cache = {
    "dataset":       config.DEFAULT_DATASET,
    "results_df":    None,
    "summary":       None,
    "ml_model":      None,
    "lstm_model":    None,
    "explainer":     None,
    "feature_names": [],
    "class_names":   [],
    "n_features":    0,
    "n_classes":     0,
    "model_meta":    {},
    "X_test":        None,
}


def _load_meta(dataset):
    path = os.path.join(config.MODELS_DIR,
                        f"meta_{dataset.lower().replace('-','')}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _models_exist(dataset):
    if dataset == "CIC-IDS2017":
        paths = [config.RF_MODEL_CICIDS, config.LR_MODEL_CICIDS, config.LSTM_MODEL_CICIDS]
    else:
        paths = [config.RF_MODEL_NSLKDD, config.LR_MODEL_NSLKDD, config.LSTM_MODEL_NSLKDD]
    return all(os.path.exists(p) for p in paths)


def _load_models(dataset):
    meta = _load_meta(dataset)
    if not meta:
        log.warning(f"No metadata for {dataset}. Run train.py first.")
        return False
    n_features  = meta.get("n_features", config.N_TOP_FEATURES)
    n_classes   = meta.get("n_classes", 2)
    class_names = meta.get("class_names", [])
    feat_names  = meta.get("feature_names", [])
    try:
        ml   = MLEnsemble.load(dataset=dataset, class_names=class_names)
        lstm = LSTMModel.load(n_features=n_features, n_classes=n_classes,
                              dataset=dataset, class_names=class_names)
    except FileNotFoundError as e:
        log.error(str(e))
        return False
    benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else 0
    exp = Explainer(rf_model=ml.rf, feature_names=feat_names,
                    dataset=dataset, class_names=class_names, benign_idx=benign_idx)
    _cache.update({
        "dataset": dataset, "ml_model": ml, "lstm_model": lstm,
        "explainer": exp, "feature_names": feat_names,
        "class_names": class_names, "n_features": n_features,
        "n_classes": n_classes, "model_meta": meta,
    })
    log.info(f"[app] Models loaded for {dataset}")
    return True


def _diverse_sample(X, n_per_class=20, max_total=5000):
    """
    Return indices that give a diverse mix — n_per_class rows per
    predicted class so all attack types appear in the dashboard table.
    Falls back to random if models not loaded.
    """
    if _cache["ml_model"] is None:
        idx = np.random.default_rng(42).choice(len(X), min(max_total, len(X)), replace=False)
        return idx

    # Quick ML prediction to get class labels for sampling
    proba      = _cache["ml_model"].predict_proba(X)
    pred_class = np.argmax(proba, axis=1)
    unique_cls = np.unique(pred_class)

    selected = []
    rng = np.random.default_rng(42)

    for cls in unique_cls:
        cls_idx = np.where(pred_class == cls)[0]
        take    = min(n_per_class, len(cls_idx))
        chosen  = rng.choice(cls_idx, take, replace=False)
        selected.extend(chosen.tolist())

    # Fill remaining quota with random rows not already selected
    selected_set = set(selected)
    remaining    = [i for i in range(len(X)) if i not in selected_set]
    if remaining and len(selected) < max_total:
        extra = rng.choice(remaining, min(max_total - len(selected), len(remaining)), replace=False)
        selected.extend(extra.tolist())

    return np.array(selected[:max_total])


def _run_pipeline(dataset):
    processed_path = (config.CICIDS_PROCESSED if dataset == "CIC-IDS2017"
                      else config.NSLKDD_PROCESSED)
    if not os.path.exists(processed_path):
        return {"error": "Processed data not found. Run train.py first."}

    df = pd.read_csv(processed_path)
    if "label_encoded" in df.columns:
        X = df.drop(columns=["label_encoded"]).values.astype(np.float32)
    else:
        X = df.values.astype(np.float32)

    # Apply feature selector
    sel_path = (config.SELECTOR_CICIDS if dataset == "CIC-IDS2017"
                else config.SELECTOR_NSLKDD)
    if os.path.exists(sel_path):
        fs = joblib.load(sel_path)
        try:
            X = fs.transform(X)
        except Exception as e:
            log.warning(f"Feature selector transform failed: {e}.")

    # Align feature count
    n_feat = _cache["n_features"]
    if X.shape[1] != n_feat:
        if X.shape[1] > n_feat:
            X = X[:, :n_feat]
        else:
            pad = np.zeros((X.shape[0], n_feat - X.shape[1]), dtype=np.float32)
            X   = np.hstack([X, pad])

    # ── DIVERSE SAMPLE: pick rows covering all attack types ──────────────
    idx = _diverse_sample(X, n_per_class=35, max_total=5000)
    X   = X[idx]
    _cache["X_test"] = X

    # Run hybrid engine
    engine     = HybridEngine(_cache["ml_model"], _cache["lstm_model"], _cache["class_names"])
    results_df = engine.run(X)

    # Risk scoring
    rs         = RiskScorer()
    results_df = rs.score_dataframe(results_df)
    summary    = rs.dashboard_stats(results_df)

    _cache["results_df"] = results_df
    _cache["summary"]    = summary
    log.info(f"[app] Pipeline done. {len(results_df)} predictions.")
    log.info(f"[app] Attack type distribution:\n{results_df['attack_class'].value_counts().to_dict()}")
    return summary


# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    dataset   = _cache["dataset"]
    meta      = _cache["model_meta"]
    models_ok = _models_exist(dataset)
    return render_template("dashboard.html", dataset=dataset,
                           datasets=config.SUPPORTED_DATASETS,
                           models_exist=models_ok, model_meta=meta)


@app.route("/api/run", methods=["POST"])
def api_run():
    data    = request.get_json(silent=True) or {}
    dataset = data.get("dataset", _cache["dataset"])
    if not _load_models(dataset):
        return jsonify({"status": "error",
                        "message": f"Models not found for {dataset}. "
                                   "Run: python train.py --dataset " + dataset}), 400
    summary = _run_pipeline(dataset)
    if "error" in summary:
        return jsonify({"status": "error", "message": summary["error"]}), 400
    return jsonify({"status": "ok", "summary": safe_json(summary)})


@app.route("/api/results")
def api_results():
    if _cache["results_df"] is None:
        return jsonify({"status": "no_data", "records": []})
    df   = _cache["results_df"]
    cols = ["attack_id", "timestamp", "src_ip", "dst_ip",
            "attack_type", "confidence_label", "risk_score",
            "severity", "badge_class", "color"]
    avail = [c for c in cols if c in df.columns]

    # ── Return diverse results: sort by attack_class then risk_score
    # so ALL attack types appear in the table, not just top-risk ones
    df_sorted = (df.sort_values(["attack_class", "risk_score"],
                                ascending=[True, False])
                   .groupby("attack_class")
                   .head(20)           # up to 20 rows per attack type
                   .sort_values("risk_score", ascending=False)
                   .head(200))

    records = df_sorted[avail].to_dict(orient="records")
    return jsonify({"status": "ok", "records": safe_json(records)})


@app.route("/api/explain/<attack_id>")
def api_explain(attack_id):
    if _cache["results_df"] is None or _cache["X_test"] is None:
        return jsonify({"error": "No results available. Run the pipeline first."}), 400
    df  = _cache["results_df"]
    row = df[df["attack_id"] == attack_id]
    if row.empty:
        return jsonify({"error": f"Attack ID {attack_id} not found."}), 404
    idx = row.index[0]
    if idx >= len(_cache["X_test"]):
        idx = len(_cache["X_test"]) - 1
    x          = _cache["X_test"][idx]
    chart_data = _cache["explainer"].explain_local(x, attack_id=attack_id, save_plot=True)
    detail     = row.iloc[0].to_dict()
    return jsonify({"status": "ok", "chart_data": safe_json(chart_data),
                    "detail": safe_json(detail)})


@app.route("/api/summary")
def api_summary():
    if _cache["summary"] is None:
        return jsonify({"status": "no_data"})
    return jsonify({"status": "ok", "summary": safe_json(_cache["summary"])})


@app.route("/api/switch-dataset", methods=["POST"])
def api_switch_dataset():
    data    = request.get_json(silent=True) or {}
    dataset = data.get("dataset", config.DEFAULT_DATASET)
    if dataset not in config.SUPPORTED_DATASETS:
        return jsonify({"status": "error", "message": "Unknown dataset"}), 400
    _cache["dataset"]    = dataset
    _cache["results_df"] = None
    _cache["summary"]    = None
    models_ok = _load_models(dataset)
    return jsonify({"status": "ok" if models_ok else "models_missing",
                    "dataset": dataset, "models_exist": models_ok,
                    "meta": safe_json(_cache["model_meta"])})


@app.route("/api/status")
def api_status():
    return jsonify({
        "status":        "OPERATIONAL",
        "dataset":       _cache["dataset"],
        "models_loaded": _cache["ml_model"] is not None,
        "results_ready": _cache["results_df"] is not None,
        "total_alerts":  len(_cache["results_df"]) if _cache["results_df"] is not None else 0,
    })


@app.route("/api/export")
def api_export():
    if _cache["results_df"] is None:
        return jsonify({"error": "No results to export."}), 400
    buf = io.StringIO()
    _cache["results_df"].to_csv(buf, index=False)
    buf.seek(0)
    return send_file(io.BytesIO(buf.getvalue().encode()), mimetype="text/csv",
                     as_attachment=True,
                     download_name=f"hybrid_ids_{_cache['dataset']}_results.csv")


@app.route("/api/model-meta")
def api_model_meta():
    meta = _cache["model_meta"] or _load_meta(_cache["dataset"])
    return jsonify({"status": "ok", "meta": safe_json(meta)})


@app.route("/api/global-shap")
def api_global_shap():
    path = os.path.join(config.SHAP_PLOTS_DIR, "shap_global_summary.png")
    if not os.path.exists(path):
        return jsonify({"exists": False})
    rel = os.path.relpath(path, config.STATIC_DIR)
    return jsonify({"exists": True, "url": f"/static/{rel}"})


if __name__ == "__main__":
    _load_models(config.DEFAULT_DATASET)
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)
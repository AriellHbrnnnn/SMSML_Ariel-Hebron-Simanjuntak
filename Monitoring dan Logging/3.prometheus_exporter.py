"""
prometheus_exporter.py
======================
Flask API yang:
  1. Melatih model RandomForest dari CSV preprocessing secara otomatis
  2. Melayani prediksi di  http://localhost:5001/predict
  3. Mengekspos metrik NYATA ke Prometheus di http://localhost:8000/metrics

Cara menjalankan (dari folder "Monitoring dan Logging"):
    python 3.prometheus_exporter.py

Install dependency dulu jika belum:
    pip install flask prometheus-client scikit-learn pandas psutil
"""

import os
import time
import threading

import numpy as np
import pandas as pd
import psutil
from flask import Flask, request, jsonify
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────
# 12 Metrik Prometheus (semua nilai dari inferensi nyata)
# ─────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "api_requests_total", "Total jumlah request API yang diterima"
)
ERROR_COUNT = Counter(
    "api_errors_total", "Total jumlah error pada API"
)
REQUEST_LATENCY = Histogram(
    "api_latency_seconds", "Latensi request API dalam detik",
    buckets=[0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
)
PREDICTION_PROB = Gauge(
    "prediction_probability", "Probabilitas prediksi default kredit (kelas 1)"
)
PREDICTION_OUTPUT = Counter(
    "prediction_output_total", "Total prediksi per kelas", ["prediction_class"]
)
CONFIDENCE_SCORE = Gauge(
    "model_confidence_score", "Confidence score prediksi model (max probability)"
)
AVG_PERSON_AGE = Gauge(
    "avg_person_age", "Rata-rata usia pemohon dari request yang masuk"
)
AVG_PERSON_INCOME = Gauge(
    "avg_person_income", "Rata-rata pendapatan pemohon dari request yang masuk"
)
AVG_LOAN_AMNT = Gauge(
    "avg_loan_amnt", "Rata-rata jumlah pinjaman dari request yang masuk"
)
AVG_LOAN_INT_RATE = Gauge(
    "avg_loan_int_rate", "Rata-rata suku bunga pinjaman dari request yang masuk"
)
CPU_USAGE = Gauge(
    "system_cpu_usage", "Persentase penggunaan CPU sistem saat ini"
)
MEMORY_USAGE = Gauge(
    "system_memory_usage", "Persentase penggunaan memori sistem saat ini"
)

# ─────────────────────────────────────────────
# Rolling buffer rata-rata fitur
# ─────────────────────────────────────────────
_feature_buffer = []
_buffer_lock = threading.Lock()


def _update_feature_averages(row: dict):
    with _buffer_lock:
        _feature_buffer.append(row)
        if len(_feature_buffer) > 50:
            _feature_buffer.pop(0)

        def mean_of(key):
            vals = [f[key] for f in _feature_buffer if key in f]
            return float(np.mean(vals)) if vals else 0.0

        AVG_PERSON_AGE.set(mean_of("person_age"))
        AVG_PERSON_INCOME.set(mean_of("person_income"))
        AVG_LOAN_AMNT.set(mean_of("loan_amnt"))
        AVG_LOAN_INT_RATE.set(mean_of("loan_int_rate"))


def _system_metrics_loop():
    while True:
        CPU_USAGE.set(psutil.cpu_percent(interval=1))
        MEMORY_USAGE.set(psutil.virtual_memory().percent)
        time.sleep(5)


# ─────────────────────────────────────────────
# Cari CSV secara otomatis
# ─────────────────────────────────────────────
def _find_csv():
    candidates = [
        "./namadataset_preprocessing/credit_risk_processed.csv",
        "../Membangun_model/namadataset_preprocessing/credit_risk_processed.csv",
        "../MLProject/namadataset_preprocessing/credit_risk_processed.csv",
        "./credit_risk_processed.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "File CSV tidak ditemukan! Letakkan file di salah satu path:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


# ─────────────────────────────────────────────
# Latih model dari CSV (otomatis saat startup)
# ─────────────────────────────────────────────
def _train_model():
    csv_path = _find_csv()
    print(f"[INFO] Memuat data dari  : {csv_path}")

    df = pd.read_csv(csv_path)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[INFO] Melatih model RandomForest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"[INFO] Akurasi model     : {acc:.4f}")
    print(f"[INFO] Jumlah fitur      : {len(X.columns)}")

    return model, X.columns.tolist()


# ─────────────────────────────────────────────
# Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)
MODEL = None
FEATURE_COLUMNS = None


@app.route("/predict", methods=["POST"])
def predict():
    REQUEST_COUNT.inc()
    start = time.time()

    try:
        body = request.get_json(force=True)
        df_input = pd.DataFrame(
            body["dataframe_split"]["data"],
            columns=body["dataframe_split"]["columns"],
        )

        # Sesuaikan kolom agar sama persis dengan saat training
        df_input = df_input.reindex(columns=FEATURE_COLUMNS, fill_value=0)

        # Inferensi nyata
        prediction = int(MODEL.predict(df_input)[0])
        proba = MODEL.predict_proba(df_input)[0]
        prob_default = float(proba[1])
        confidence = float(np.max(proba))

        # Update metrik dari nilai NYATA
        PREDICTION_PROB.set(prob_default)
        CONFIDENCE_SCORE.set(confidence)
        PREDICTION_OUTPUT.labels(prediction_class=str(prediction)).inc()
        _update_feature_averages(df_input.iloc[0].to_dict())

        REQUEST_LATENCY.observe(time.time() - start)

        return jsonify({
            "prediction": prediction,
            "probability_default": round(prob_default, 4),
            "confidence": round(confidence, 4),
        })

    except Exception as exc:
        ERROR_COUNT.inc()
        REQUEST_LATENCY.observe(time.time() - start)
        return jsonify({"error": str(exc)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


if __name__ == "__main__":
    API_PORT  = 5001
    PROM_PORT = 8000

    MODEL, FEATURE_COLUMNS = _train_model()

    threading.Thread(target=_system_metrics_loop, daemon=True).start()

    start_http_server(PROM_PORT)
    print(f"\n[INFO] Prometheus metrics : http://localhost:{PROM_PORT}/metrics")
    print(f"[INFO] Flask API predict  : http://localhost:{API_PORT}/predict")
    print(f"[INFO] Health check       : http://localhost:{API_PORT}/health")
    print("[INFO] Tekan Ctrl+C untuk berhenti\n")

    app.run(host="0.0.0.0", port=API_PORT)

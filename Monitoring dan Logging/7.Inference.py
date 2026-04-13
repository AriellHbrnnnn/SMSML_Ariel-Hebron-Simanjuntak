"""
inference.py
============
Mengirim data NYATA dari CSV ke endpoint prediksi.
Jalankan SETELAH 3.prometheus_exporter.py sudah berjalan.

Cara menjalankan (dari folder "Monitoring dan Logging"):
    python 7.Inference.py
"""

import json
import os
import time

import pandas as pd
import requests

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
        "File CSV tidak ditemukan! Pastikan salah satu path berikut ada:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


def run_inference(api_url: str = "http://localhost:5001/predict",
                  delay: float = 1.0,
                  max_rows: int = 200):

    csv_path = _find_csv()
    print(f"Memuat data dari : {csv_path}")

    df = pd.read_csv(csv_path)

    # Hapus kolom target jika ada
    if "loan_status" in df.columns:
        df = df.drop(columns=["loan_status"])

    if max_rows > 0:
        df = df.head(max_rows)

    feature_columns = df.columns.tolist()
    print(f"Jumlah baris     : {len(df)}")
    print(f"Jumlah fitur     : {len(feature_columns)}")
    print(f"Mengirim ke      : {api_url}")
    print("-" * 55)

    headers = {"Content-Type": "application/json"}
    success = 0
    errors  = 0

    for idx, row in df.iterrows():
        payload = {
            "dataframe_split": {
                "columns": feature_columns,
                "data":    [row.tolist()],
            }
        }

        try:
            resp = requests.post(
                api_url,
                data=json.dumps(payload),
                headers=headers,
                timeout=10,
            )

            if resp.status_code == 200:
                result = resp.json()
                success += 1
                print(
                    f"[{idx:>5}] Prediksi={result['prediction']} | "
                    f"P(default)={result['probability_default']:.4f} | "
                    f"Confidence={result['confidence']:.4f}"
                )
            else:
                errors += 1
                print(f"[{idx:>5}] ERROR {resp.status_code}: {resp.text[:60]}")

        except requests.exceptions.ConnectionError:
            errors += 1
            print(
                f"[{idx:>5}] Gagal koneksi! Pastikan 3.prometheus_exporter.py "
                "sudah berjalan di terminal lain."
            )
            break

        except Exception as exc:
            errors += 1
            print(f"[{idx:>5}] Exception: {exc}")

        time.sleep(delay)

    print("-" * 55)
    print(f"Selesai. Berhasil: {success} | Error: {errors}")


if __name__ == "__main__":
    run_inference(
        api_url  = "http://localhost:5001/predict",
        delay    = 1.0,    # jeda 1 detik antar request
        max_rows = 200,    # kirim 200 baris pertama dari CSV
    )

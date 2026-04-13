# 🤖 Credit Risk Prediction System — End-to-End MLOps Pipeline

> A complete MLOps pipeline for credit risk prediction, covering data preprocessing, model training, CI/CD automation, Docker containerization, and real-time monitoring with alerting.

---

## 📌 Project Overview

This project implements a full MLOps lifecycle for a **binary classification** task — predicting whether a loan applicant will default (credit risk). The pipeline is built from scratch, starting from raw data exploration all the way to a production-ready system with automated retraining, model serving, and real-time monitoring.

**Model Performance:**
- Algorithm: Random Forest Classifier
- Accuracy: **93.29%**
- Dataset: 32,581 records, 12 features
- Train/Test Split: 80/20 (stratified)

---

## 🗂️ Repository Structure

```
SMSML_Ariel Hebron Simanjuntak/
│
├── credit_risk_dataset.csv                    # Raw dataset
│
├── Eksperimen_SML_Ariel-Hebron-Simanjuntak/   # Kriteria 1: Eksperimen & Preprocessing
│   └── Eksperimen_SML_Ariel-Hebron-Simanjuntak.txt  # Link GitHub repo
│
├── Membangun_model/                           # Kriteria 2: Membangun Model
│   ├── modelling.py                           # Training script (basic)
│   ├── modelling_tuning.py                    # Training script (with tuning)
│   ├── requirements.txt                       # Dependencies
│   ├── namadataset_preprocessing/
│   │   └── credit_risk_processed.csv          # Preprocessed dataset
│   ├── screenshoot_artifak.jpeg               # MLflow artifacts screenshot
│   └── screenshoot_dashboard.jpeg             # MLflow dashboard screenshot
│
├── Workflow-CI/                               # Kriteria 3: CI/CD Workflow
│   └── Workflow-CI.txt                        # Link GitHub repo
│
└── Monitoring dan Logging/                    # Kriteria 4: Monitoring & Alerting
    ├── 1.bukti_serving/
    │   └── serving_docker.png                 # Model serving proof
    ├── 2.prometheus.yml                       # Prometheus configuration
    ├── 3.prometheus_exporter.py               # Flask API + Prometheus exporter
    ├── 4.bukti monitoring Prometheus/         # Prometheus metrics screenshots
    ├── 5.bukti monitoring Grafana/            # Grafana dashboard screenshots
    ├── 6.bukti alerting Grafana/              # Alert rules & notifications screenshots
    └── 7.Inference.py                         # Real inference script
```

---

## 🔗 GitHub Repositories

| Repository | Link |
|---|---|
| Eksperimen & Preprocessing | [Eksperimen_SML_Ariel-Hebron-Simanjuntak](https://github.com/AriellHbrnnnn/Eksperimen_SML_Ariel-Hebron-Simanjuntak) |
| CI/CD Workflow | [Workflow-CI](https://github.com/AriellHbrnnnn/Workflow-CI) |

---

## 📊 Dataset

**Credit Risk Dataset** — sourced from [Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)

| Feature | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income |
| `person_home_ownership` | Home ownership status |
| `person_emp_length` | Employment length (years) |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Loan grade (A–G) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Loan interest rate |
| `loan_percent_income` | Loan-to-income ratio |
| `cb_person_default_on_file` | Historical default (Y/N) |
| `cb_person_cred_hist_length` | Credit history length |
| `loan_status` | **Target** — 0 = No Default, 1 = Default |

---

## ⚙️ Kriteria 1: Data Preprocessing

Preprocessing pipeline steps (notebook + automated script):

1. **Data Loading** — Load raw CSV dataset
2. **EDA** — Missing values, distributions, correlation heatmap, outlier detection
3. **Handle Missing Values** — Fill `person_emp_length` and `loan_int_rate` with median
4. **Remove Outliers** — `person_age > 100` and `person_emp_length > 60`
5. **Binary Encoding** — `cb_person_default_on_file`: Y→1, N→0
6. **Ordinal Encoding** — `loan_grade`: A=1, B=2, ... G=7
7. **One-Hot Encoding** — `person_home_ownership`, `loan_intent`
8. **Standardization** — StandardScaler on 7 numerical features
9. **Train-Test Split** — 80/20, stratified, random_state=42

**Run automated preprocessing:**
```bash
cd preprocessing/
python automate_Ariel-Hebron-Simanjuntak.py \
  --input ../credit_risk_dataset_raw/credit_risk_dataset.csv \
  --output_dir ./credit_risk_dataset_preprocessing
```

---

## 🧠 Kriteria 2: Model Training

### Setup

```bash
cd Membangun_model/
pip install -r requirements.txt
```

### Basic Training

```bash
# Start MLflow tracking server first
mlflow ui --host 127.0.0.1 --port 5000

# Run training
python modelling.py
```

### Hyperparameter Tuning

```bash
python modelling_tuning.py
```

### MLflow Tracking

| Parameter | Value |
|---|---|
| Tracking URI | `http://127.0.0.1:5000` |
| Experiment | `Credit Risk - Basic` |
| Algorithm | RandomForestClassifier |
| n_estimators | 100 |
| Accuracy | **93.29%** |

Access MLflow dashboard at: `http://localhost:5000`

---

## 🔄 Kriteria 3: CI/CD Workflow

GitHub Actions workflow automatically retrains the model on every push to `main`.

**Workflow stages:**
1. Checkout repository
2. Set up Python 3.12.7
3. Check environment
4. Install dependencies
5. Run MLflow project
6. Get latest MLflow run ID
7. Install Python dependencies
8. Upload artifacts to GitHub
9. Build Docker model image
10. Push Docker image to Docker Hub

**Required GitHub Secrets:**

| Secret | Description |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token |

**Docker Hub Image:**
```bash
docker pull arielhebron/credit-risk-model:latest
```

---

## 📡 Kriteria 4: Monitoring & Alerting

### Architecture

```
Flask API (port 5001) ──► Prometheus Exporter (port 8000) ──► Prometheus (port 9090) ──► Grafana (port 3000)
         ▲                                                                                        │
         │                                                                                        ▼
  Inference.py                                                                          Email Alerting
```

### Setup & Run

**1. Install dependencies:**
```bash
pip install flask prometheus-client scikit-learn pandas psutil requests
```

**2. Start the exporter + API (Terminal 1):**
```bash
cd "Monitoring dan Logging/"
python 3.prometheus_exporter.py
```

**3. Send real inference requests (Terminal 2):**
```bash
python 7.Inference.py \
  --data_path ../Membangun_model/namadataset_preprocessing/credit_risk_processed.csv
```

**4. Start Prometheus (Terminal 3):**
```bash
cd /path/to/prometheus/
./prometheus --config.file="path/to/2.prometheus.yml"
```

**5. Start Grafana (Terminal 4):**
```bash
cd "C:/Program Files/GrafanaLabs/grafana/bin/"
./grafana-server --config="path/to/custom.ini"
```

### Monitored Metrics (10 metrics)

| # | Metric | Type | Description |
|---|---|---|---|
| 1 | `api_requests_total` | Counter | Total API requests received |
| 2 | `api_errors_total` | Counter | Total API errors |
| 3 | `api_latency_seconds` | Histogram | Request latency in seconds |
| 4 | `prediction_probability` | Gauge | Default probability from model |
| 5 | `prediction_output_total` | Counter | Total predictions per class |
| 6 | `model_confidence_score` | Gauge | Model confidence score |
| 7 | `avg_person_age` | Gauge | Average applicant age |
| 8 | `avg_person_income` | Gauge | Average applicant income |
| 9 | `avg_loan_amnt` | Gauge | Average loan amount |
| 10 | `system_cpu_usage` | Gauge | System CPU usage % |

### Alert Rules (Grafana)

| Alert | Condition | Notification |
|---|---|---|
| High API Requests | `api_requests_total > 10` | Email |
| High CPU Usage | `system_cpu_usage > 1` | Email |
| High Prediction Probability | `prediction_probability > 0.8` | Email |

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Get credit risk prediction |
| `/health` | GET | Health check |
| `localhost:8000/metrics` | GET | Prometheus metrics |

**Example request:**
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataframe_split": {
      "columns": ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length"],
      "data": [[28, 55000, 5, 10000, 11.5, 0.18, 4]]
    }
  }'
```

**Example response:**
```json
{
  "prediction": 0,
  "probability_default": 0.23,
  "confidence": 0.77
}
```

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.12.7 |
| ML Framework | scikit-learn |
| Experiment Tracking | MLflow 2.19.0 |
| CI/CD | GitHub Actions |
| Containerization | Docker |
| API Framework | Flask |
| Monitoring | Prometheus |
| Visualization | Grafana |
| Data Processing | pandas, numpy |
| Model Registry | DagsHub |

---

## 🚀 Quick Start

```bash
# 1. Clone repository
git clone https://github.com/AriellHbrnnnn/Eksperimen_SML_Ariel-Hebron-Simanjuntak.git

# 2. Install dependencies
pip install -r Membangun_model/requirements.txt
pip install flask prometheus-client psutil

# 3. Run preprocessing
python preprocessing/automate_Ariel-Hebron-Simanjuntak.py

# 4. Train model
python Membangun_model/modelling.py

# 5. Start monitoring
python "Monitoring dan Logging/3.prometheus_exporter.py"
```

---

## 👤 Author

**Ariel Hebron Simanjuntak**

---

## 📄 License

This project is created for educational purposes as part of the Dicoding Machine Learning course submission.

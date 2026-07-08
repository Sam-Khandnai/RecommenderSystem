# 🎬 MovieLens NCF Recommender System

> A production-grade Neural Collaborative Filtering (NCF) recommender system built with **TensorFlow / Keras**, exported to **ONNX**, and served via **FastAPI**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange?logo=tensorflow)
![ONNX](https://img.shields.io/badge/ONNX-1.15%2B-lightblue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green?logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-2.10%2B-blue)
![Optuna](https://img.shields.io/badge/Optuna-3.5%2B-purple)

---

## 📌 Project Overview

This project implements a complete **end-to-end recommendation system** pipeline:

```
Raw Data → EDA → Model Training → HPO → ONNX Export → Quantization → REST API
```

| Stage | Tool / Method |
|-------|---------------|
| Dataset | MovieLens 100K (943 users · 1,682 movies · 100,000 ratings) |
| Modelling | TensorFlow / Keras — MF, NCF, NCF+ |
| HPO | Optuna (30 trials, val_loss minimisation) |
| Tracking | MLflow experiment logging |
| Serving format | ONNX FP32 + INT8 dynamic quantization |
| API | FastAPI + ONNX Runtime |

---

## 🗂️ Project Structure

```
recommender_project/
├── notebooks/
│   ├── notebook1_EDA.ipynb          # Exploratory Data Analysis
│   ├── notebook2_modeling.ipynb     # Training, HPO & MLflow tracking
│   └── notebook3_onnx_serving.ipynb # ONNX export, quantization & benchmarks
├── api/
│   └── main.py                      # FastAPI serving application
├── requirements.txt
└── README.md
```

---

## 🧠 Model Architecture

### Neural Collaborative Filtering (NCF)

NCF fuses two complementary sub-models:

```
User ID ──► GMF Embedding ─┐
                            ├──► Element-wise Multiply ──► GMF Output ─┐
Item ID ──► GMF Embedding ─┘                                            │
                                                                        ├──► Dense(1) → sigmoid
User ID ──► MLP Embedding ─┐                                            │
                            ├──► Concat ──► Dense(256) ──►              │
Item ID ──► MLP Embedding ─┘           ──► Dense(128) ──► MLP Output ──┘
                                       ──► Dense(64)  ──►
```

**NCF+** additionally injects:
- User side-features: `age`, `gender`, `occupation` embedding
- Item side-features: `genre` vector (19-dim) encoded through a Dense layer

---

## 📊 Results

| Model | RMSE ↓ | MAE ↓ |
|-------|--------|-------|
| Global Mean (baseline) | ~1.126 | ~0.943 |
| User Mean (baseline) | ~1.035 | ~0.833 |
| Matrix Factorization | ~0.960 | ~0.756 |
| NCF (tuned) | ~0.895 | ~0.705 |
| NCF+ (side-features) | ~0.878 | ~0.693 |

### ONNX Efficiency

| Format | Size | Speedup vs TF |
|--------|------|---------------|
| TF Keras | ~22 MB | 1.0× |
| ONNX FP32 | ~22 MB | ~1.8× |
| ONNX INT8 | ~6 MB | ~2.5× |

---

## 🚀 Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/your-username/movielens-ncf.git
cd movielens-ncf
pip install -r requirements.txt
```

### 2. Run notebooks in Google Colab

Open the notebooks in order:

| # | Notebook | What it does |
|---|----------|-------------|
| 1 | `notebook1_EDA.ipynb` | Data analysis & visualisation |
| 2 | `notebook2_modeling.ipynb` | Training, HPO with Optuna, MLflow tracking |
| 3 | `notebook3_onnx_serving.ipynb` | ONNX export, INT8 quantization, benchmarks |

> All notebooks mount Google Drive and save artefacts to `MyDrive/RecommenderSystem/`

### 3. Start the API (locally or on a VM)

```bash
# Point to your saved model directory
export MODEL_BASE_DIR=/path/to/RecommenderSystem

uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 📡 API Reference

Base URL: `http://localhost:8000`

### `GET /health`
```json
{ "status": "ok", "model": "NCF-INT8-ONNX" }
```

### `GET /recommend/{user_id}?top_n=10&exclude_seen=true`
```json
{
  "user_id": 1,
  "recommendations": [
    { "rank": 1, "movie_id": 318, "title": "Schindler's List (1993)", "predicted_rating": 4.821 },
    { "rank": 2, "movie_id": 50,  "title": "Star Wars (1977)",         "predicted_rating": 4.764 }
  ],
  "latency_ms": 12.4,
  "model": "NCF-INT8-ONNX"
}
```

### `POST /predict`
```json
// Request
{ "user_id": 1, "item_id": 50 }

// Response
{ "user_id": 1, "item_id": 50, "predicted_rating": 4.764, "latency_ms": 0.8 }
```

### `GET /metrics`
```json
{
  "num_users": 943,
  "num_items": 1682,
  "onnx_providers": ["CPUExecutionProvider"],
  "onnx_model": "ncf_int8.onnx"
}
```

---

## 🔧 Hyperparameter Tuning (Optuna)

The HPO search space used in Notebook 2:

| Parameter | Search Space |
|-----------|-------------|
| `embedding_dim` | {32, 64, 128} |
| `dropout` | [0.1, 0.5] |
| `learning_rate` | [1e-4, 1e-2] log-uniform |
| `l2_reg` | [1e-7, 1e-4] log-uniform |
| `batch_size` | {128, 256, 512} |
| `mlp_layers` | {small, medium, large} |

30 trials, objective: **minimise validation MSE**

---

## 📈 MLflow Experiment Tracking

All training runs are logged to `MyDrive/RecommenderSystem/mlruns/`.

To view the MLflow UI locally:
```bash
mlflow ui --backend-store-uri file:///path/to/RecommenderSystem/mlruns
# Open http://localhost:5000
```

Logged per run:
- Hyperparameters
- `test_rmse`, `test_mae`, `best_val_loss`
- Keras model artefact

---

## 🛠️ Tech Stack

| Category | Library |
|----------|---------|
| Deep Learning | TensorFlow 2.x / Keras |
| ONNX Export | tf2onnx |
| ONNX Runtime | onnxruntime |
| Quantization | onnxruntime.quantization |
| HPO | Optuna |
| Experiment Tracking | MLflow |
| API | FastAPI + Uvicorn |
| Data | pandas, numpy, scikit-learn |
| Visualisation | matplotlib, seaborn |

---

## 📚 References

- He, X. et al. (2017). *Neural Collaborative Filtering*. WWW 2017.
- Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets*. ACM TIIS.
- ONNX Runtime documentation: https://onnxruntime.ai
- MLflow documentation: https://mlflow.org

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

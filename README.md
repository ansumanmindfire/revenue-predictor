# Movie Revenue Predictor

End-to-end machine learning application for predicting movie box-office revenue, built with a PyTorch + Scikit-learn training pipeline exported to a **single self-contained ONNX model**, a FastAPI inference service, a React + TypeScript frontend, and PostgreSQL prediction logging.

## Architecture

- **`ml/`**: Training and export pipeline (PyTorch, Scikit-learn, MLflow, `skl2onnx`). Trains a regression ANN on `movies_metadata.csv` and merges the fitted `ColumnTransformer` preprocessor with the neural network into a single `artifacts/models/model.onnx` file.
- **`backend/`**: FastAPI inference service powered by `onnxruntime` and SQLAlchemy + PostgreSQL. Loads `model.onnx` directly with zero `scikit-learn`, `pandas`, or `joblib` dependencies.
- **`frontend/`**: React 19 + TypeScript + Tailwind CSS v4 dashboard (Vite) for submitting movie metadata and viewing prediction history.
- **`postgres`**: PostgreSQL 16 database storing prediction requests, predicted revenues, and request timings.
- **`artifacts/`**: Shared model artifacts (`artifacts/models/model.onnx` and training checkpoint `model.pth`).
- **`experiments/`**: Persistent MLflow tracking database (`experiments/mlflow/mlflow.db`).

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` if needed:
   ```bash
   cp .env.example .env
   ```
2. Start PostgreSQL, the FastAPI backend, and the React frontend:
   ```bash
   docker compose up --build
   ```
   - Frontend: `http://localhost:3000`
   - Backend API & docs: `http://localhost:8000/docs`

3. (Optional) Run ML training & ONNX export via the `training` profile:
   ```bash
   docker compose --profile training run --rm ml python src/train.py
   docker compose --profile training run --rm ml python src/export.py
   ```

## Local Development

- **Frontend:**
  ```bash
  cd frontend
  npm install
  npm run dev
  ```
- **Backend:**
  ```bash
  cd backend
  pip install -r requirements.txt
  uvicorn main:app --reload --port 8000
  ```
- **ML:**
  ```bash
  cd ml
  pip install -r requirements.txt
  python src/train.py
  python src/export.py
  ```

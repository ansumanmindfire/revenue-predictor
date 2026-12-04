# Regression ML Platform

An end-to-end machine learning platform for regression tasks, structured with clean architectural boundaries between model training and production inference.

## Architecture

- **`ml/`**: On-demand ML training component (PyTorch, Scikit-learn, MLflow, TensorBoard, ONNX) responsible for dataset loading, preprocessing, model training, evaluation, experiment tracking, and ONNX export.
- **`backend/`**: FastAPI inference service powered by ONNX Runtime. Loads exported ONNX models and preprocessing artifacts without depending on PyTorch.
- **`artifacts/`**: Shared storage for exported model files (`model.onnx`, `model.pth`) and preprocessing artifacts (`preprocessor.pkl`).
- **`experiments/`**: Persistent storage for MLflow tracking data and TensorBoard logs.

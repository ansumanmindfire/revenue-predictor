"""Regression model evaluation on the held-out test dataset."""

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from model import RegressionANN
import mlflow

def evaluate_model(
    model: RegressionANN,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Evaluate the trained model on the test set and print regression metrics."""
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(X_test, dtype=torch.float32)
        preds_log = model(inputs).squeeze(1).numpy()

    preds_dollars = np.expm1(preds_log)
    targets_dollars = np.expm1(y_test)

    mae = mean_absolute_error(targets_dollars, preds_dollars)
    mse = mean_squared_error(targets_dollars, preds_dollars)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets_dollars, preds_dollars)

    metrics = {
        "test_mae": mae,
        "test_mse": mse,
        "test_rmse": rmse,
        "test_r2": r2,
    }

    print("\n--- Test Set Evaluation (Dollar Scale) ---")
    print(f"MAE  : ${mae:,.2f}")
    print(f"MSE  : {mse:,.2f}")
    print(f"RMSE : ${rmse:,.2f}")
    print(f"R2   : {r2:.4f}")

    if mlflow.active_run() is not None:
        mlflow.log_metrics(metrics)

    return metrics

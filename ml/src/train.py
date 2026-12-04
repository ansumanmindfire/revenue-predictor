"""Main training pipeline for the movie revenue regression ANN."""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from constants import MODEL_PATH, DATASET_PATH, MLFLOW_DIR, SELECTED_FEATURES
from data import prepare_datasets
from evaluate import evaluate_model
from model import RegressionANN
import mlflow

# Training entry point


def train(
    epochs: int = 22,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)

    X_train, X_val, X_test, y_train, y_val, y_test, _, _ = prepare_datasets(seed=seed)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    model = RegressionANN(input_dim=input_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")
    mlflow.set_experiment("movie-revenue-regression")

    best_val_loss = float("inf")

    with mlflow.start_run() as run:
        mlflow.log_params({
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "input_dim": input_dim
        })

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item() * batch_x.size(0)

            train_loss = train_loss_sum / len(train_dataset)

            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    loss = criterion(model(batch_x), batch_y)
                    val_loss_sum += loss.item() * batch_x.size(0)

            val_loss = val_loss_sum / len(val_dataset)
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                },
                MODEL_PATH,
            )

            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(
                    f"Epoch [{epoch:03d}/{epochs:03d}] "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
                )
        
        mlflow.log_metrics({"best_val_loss": best_val_loss})

        checkpoint = torch.load(MODEL_PATH)
        model.load_state_dict(checkpoint["model_state_dict"])
        evaluate_model(model, X_test, y_test)

        print(f"\nBest model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()

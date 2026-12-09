FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV DATASET_PATH=/app/data/movies_metadata.csv
ENV ARTIFACTS_DIR=/app/artifacts/models
ENV BACKUP_DIR=/app/artifacts/backup
ENV MLFLOW_DIR=/app/experiments/mlflow

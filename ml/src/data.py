"""Data loading and preprocessing for the movie revenue regression pipeline"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from constants import (
    CATEGORICAL_FEATURES,
    CSV_COLUMNS,
    DATASET_PATH,
    NUMERICAL_FEATURES,
    PREPROCESSOR_PATH,
    SELECTED_FEATURES,
)


def prepare_datasets(
    csv_path: Path = DATASET_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    seed: int = 42,
):

    df = pd.read_csv(csv_path, usecols=CSV_COLUMNS)
    for col in ("revenue", "budget", "runtime"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["revenue"].notna() & (df["revenue"] > 0)].copy()

    df[["budget", "runtime"]] = df[["budget", "runtime"]].where(df[["budget", "runtime"]] > 0)

    release_dates = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = release_dates.dt.year
    df["release_month"] = release_dates.dt.month
    df["primary_genre"] = df["genres"].str.extract(r"'name': '([^']+)'")[0]
    df["primary_country"] = df["production_countries"].str.extract(r"'iso_3166_1': '([^']+)'")[0]
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("")

    X = df[SELECTED_FEATURES]
    y = np.log1p(df["revenue"].to_numpy(dtype=np.float32))

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(missing_values="", strategy="constant", fill_value="Unknown")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)

    feature_names = list(preprocessor.get_feature_names_out())
    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test,
        preprocessor,
        feature_names,
    )

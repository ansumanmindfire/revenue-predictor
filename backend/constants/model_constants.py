"""Application and ML feature constants for the inference backend."""

APP_TITLE = "Movie Revenue Regression API"

NUMERICAL_FEATURES = [
    "budget",
    "runtime",
    "release_year",
    "release_month",
]

CATEGORICAL_FEATURES = [
    "original_language",
    "primary_genre",
    "primary_country",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

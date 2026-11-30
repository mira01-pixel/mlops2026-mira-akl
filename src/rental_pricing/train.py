import os
import subprocess

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rental_pricing.base import Stage

TARGET = "nightly_price"
CAT = ["room", "property", "area_code", "host_response"]
DROP = ["row_id", "listing_key", "amenities", "bath_desc",
        "host_start", "first_review", "last_review", TARGET]
MODEL_NAME = "rental-pricing"


def make_preprocessor(num_cols, linear):
    if linear:
        num_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    else:
        num_steps = "passthrough"
    cat_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20),
    )
    return ColumnTransformer([
        ("num", num_steps, num_cols),
        ("cat", cat_steps, CAT),
    ])


def make_model(kind, num_cols):
    if kind == "ridge":
        return TransformedTargetRegressor(
            regressor=Pipeline([
                ("pre", make_preprocessor(num_cols, linear=True)),
                ("model", Ridge(alpha=1.0)),
            ]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
    if kind == "hgb":
        return Pipeline([
            ("pre", make_preprocessor(num_cols, linear=False)),
            ("model", HistGradientBoostingRegressor(loss="absolute_error", random_state=42)),
        ])
    raise ValueError(f"Unknown model kind: {kind}")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


class Trainer(Stage):
    """Trains one model family, logs it to MLflow and registers a new version."""

    def __init__(self, kind="hgb", alias=None):
        self.kind = kind
        self.alias = alias

    def run(self, data_path):
        df = pd.read_csv(data_path)
        num_cols = [c for c in df.columns if c not in DROP + CAT]
        X = df.drop(columns=TARGET)
        y = df[TARGET]

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        mlflow.set_experiment(MODEL_NAME)
        with mlflow.start_run():
            model = make_model(self.kind, num_cols)
            model.fit(X_train, y_train)
            val_mae = mean_absolute_error(y_val, model.predict(X_val))
            baseline_mae = mean_absolute_error(y_val, [y_train.median()] * len(y_val))

            model.fit(X, y)

            mlflow.log_params({"model_kind": self.kind, "data_path": data_path, "n_rows": len(df)})
            mlflow.log_metrics({"val_mae": val_mae, "baseline_mae": baseline_mae})
            mlflow.set_tag("git_commit", git_commit())
            info = mlflow.sklearn.log_model(
                model, name="model", registered_model_name=MODEL_NAME,
                serialization_format="cloudpickle",
            )
        if self.alias:
            mlflow.MlflowClient().set_registered_model_alias(
                MODEL_NAME, self.alias, info.registered_model_version
            )
        print(f"{self.kind}: val MAE {val_mae:.2f} (baseline {baseline_mae:.2f}), "
              f"registered as version {info.registered_model_version}")
        return info
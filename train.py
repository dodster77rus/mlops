
import os
import subprocess

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, TARGET, TRAIN_PATH


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001",
)

EXPERIMENT_NAME = "domclick_price_regression"
N_SPLITS = 5
RIDGE_ALPHA = 1.0


def build_regression(regressor):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", regressor),
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def build_models():
    return {
        "baseline_const": DummyRegressor(
            strategy="constant",
            constant=10_000_000,
        ),
        "baseline_median": DummyRegressor(
            strategy="median",
        ),
        "linear_regression": build_regression(
            LinearRegression(),
        ),
        "ridge": build_regression(
            Ridge(alpha=RIDGE_ALPHA),
        ),
    }


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(
            mean_absolute_percentage_error(y_true, y_pred) * 100
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()


def get_git_dirty():
    return bool(subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip())


def get_data_hash():
    with open("dvc.lock", encoding="utf-8") as file:
        lock = yaml.safe_load(file)

    outputs = lock["stages"]["prepare_data"]["outs"]

    return next(
        item["md5"]
        for item in outputs
        if item["path"] == TRAIN_PATH.as_posix()
    )


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train = pd.read_csv(TRAIN_PATH)

    X = train[FEATURES]
    y = train[TARGET]
    groups = train["building_group"]

    cv = GroupKFold(n_splits=N_SPLITS)

    git_commit = get_git_commit()
    git_dirty = get_git_dirty()
    data_hash = get_data_hash()

    results = []

    for name, estimator in build_models().items():
        print(f"\nОбучение: {name}")

        with mlflow.start_run(run_name=name) as run:
            params = {
                "model": name,
                "n_train": len(train),
                "n_groups": groups.nunique(),
                "cv_folds": N_SPLITS,
                "cv_method": "GroupKFold",
                "features": ",".join(FEATURES),
                "log_target": name in [
                    "linear_regression",
                    "ridge",
                ],
            }

            if name == "ridge":
                params["alpha"] = RIDGE_ALPHA

            if name == "baseline_const":
                params["constant"] = 10_000_000

            mlflow.log_params(params)

            mlflow.set_tags({
                "git_commit": git_commit,
                "git_dirty": str(git_dirty),
                "dvc_data_hash": data_hash,
            })

            # Групповая кросс-валидация.
            cv_predictions = cross_val_predict(
                estimator,
                X,
                y,
                groups=groups,
                cv=cv,
            )

            cv_metrics = evaluate(y, cv_predictions)

            # Обучение на всей train-выборке.
            model = clone(estimator)
            model.fit(X, y)

            train_predictions = model.predict(X)
            train_metrics = evaluate(y, train_predictions)

            mlflow.log_metrics({
                f"cv_{key}": value
                for key, value in cv_metrics.items()
            })

            mlflow.log_metrics({
                f"train_{key}": value
                for key, value in train_metrics.items()
            })

            # Сохранение модели в MLflow.
            model_kwargs = {
                "name": "model"
            } if mlflow.__version__.startswith("3.") else {
                "artifact_path": "model"
            }

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                input_example=X.head(3),
                serialization_format="cloudpickle",
                **model_kwargs,
            )

            mlflow.set_tag("model_uri", model_info.model_uri)

            # Сохранение прогнозов кросс-валидации.
            predictions = X.copy()
            predictions["y_true"] = y
            predictions["y_pred"] = cv_predictions
            predictions["abs_error"] = np.abs(
                y - cv_predictions
            )

            mlflow.log_text(
                predictions.to_csv(index=False),
                "cv_predictions.csv",
            )

            # Коэффициенты линейных моделей.
            if name in ["linear_regression", "ridge"]:
                regressor = model.regressor_.named_steps[
                    "regressor"
                ]

                coefficients = dict(zip(
                    FEATURES,
                    map(float, regressor.coef_),
                    strict=True,
                ))

                mlflow.log_dict(
                    coefficients,
                    "coefficients.json",
                )

            results.append({
                "model": name,
                **cv_metrics,
                "run_id": run.info.run_id,
            })

            print(f"Train MAE: {train_metrics['mae']:,.0f} руб.")
            print(f"CV MAE:    {cv_metrics['mae']:,.0f} руб.")
            print(f"CV MAPE:   {cv_metrics['mape']:.2f}%")
            print(f"CV RMSE:   {cv_metrics['rmse']:,.0f} руб.")
            print(f"CV R2:     {cv_metrics['r2']:.4f}")
            print(f"Run ID:    {run.info.run_id}")

    summary = pd.DataFrame(results).sort_values("mae")

    print("\nСравнение моделей:")
    print(summary.to_string(index=False))

    best = summary.iloc[0]

    print(f"\nЛучшая модель по CV MAE: {best['model']}")
    print(f"Best MAE: {best['mae']:,.0f} руб.")
    print(f"Best Run ID: {best['run_id']}")


if __name__ == "__main__":
    main()

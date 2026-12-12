import argparse

import mlflow
from mlflow.tracking import MlflowClient

from train import TRACKING_URI


MODEL_NAME = "LinReg"
MODEL_ALIAS = "champion"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--baseline-run", required=True)
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    run = client.get_run(args.run_id)
    baseline = client.get_run(args.baseline_run)

    model_mae = run.data.metrics["test_mae"]
    baseline_mae = baseline.data.metrics["test_mae"]

    if model_mae >= baseline_mae:
        raise ValueError(
            "Модель не превосходит baseline"
        )

    model_uri = run.data.tags["model_uri"]

    version = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version.version,
    )

    client.set_model_version_tag(
        MODEL_NAME,
        version.version,
        "validation_status",
        "approved",
    )

    client.set_model_version_tag(
        MODEL_NAME,
        version.version,
        "algorithm",
        run.data.params["model"],
    )

    print(f"\nМодель: {MODEL_NAME}")
    print(f"Версия: {version.version}")
    print(f"Алиас: {MODEL_ALIAS}")
    print(f"Test MAE: {model_mae:,.0f} руб.")
    print(f"URI: models:/{MODEL_NAME}@{MODEL_ALIAS}")


if __name__ == "__main__":
    main()

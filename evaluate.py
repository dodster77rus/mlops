import argparse

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient

from prepare_data import FEATURES, TARGET, TEST_PATH
from train import TRACKING_URI, evaluate


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ridge-run", required=True)
    parser.add_argument("--baseline-run", required=True)

    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    test = pd.read_csv(TEST_PATH)

    X = test[FEATURES]
    y = test[TARGET]

    results = []

    for name, run_id in [
        ("baseline_median", args.baseline_run),
        ("ridge", args.ridge_run),
    ]:
        run = client.get_run(run_id)
        model_uri = run.data.tags["model_uri"]

        model = mlflow.sklearn.load_model(model_uri)

        predictions = model.predict(X)
        metrics = evaluate(y, predictions)

        for key, value in metrics.items():
            client.log_metric(
                run_id,
                f"test_{key}",
                value,
            )

        results.append({
            "model": name,
            **metrics,
        })

        print(f"\nМодель: {name}")
        print(f"Test MAE:  {metrics['mae']:,.0f} руб.")
        print(f"Test MAPE: {metrics['mape']:.2f}%")
        print(f"Test RMSE: {metrics['rmse']:,.0f} руб.")
        print(f"Test R2:   {metrics['r2']:.4f}")

    summary = pd.DataFrame(results)

    baseline_mae = results[0]["mae"]
    ridge_mae = results[1]["mae"]

    improvement = (1 - ridge_mae / baseline_mae) * 100

    print("\nРезультаты тестирования:")
    print(summary.to_string(index=False))

    print(f"\nСнижение MAE: {improvement:.2f}%")

    if ridge_mae < baseline_mae:
        print("Критерий качества выполнен.")
    else:
        print("Критерий качества не выполнен.")


if __name__ == "__main__":
    main()

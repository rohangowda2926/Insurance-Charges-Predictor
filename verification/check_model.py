"""Recompute held-out metrics from the committed model and dataset."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml" / "insurance.csv"
MODEL = ROOT / "app" / "app" / "model.joblib"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate() -> dict:
    frame = pd.read_csv(DATA)
    x = frame.drop(columns=["charges"])
    y = frame["charges"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    model = joblib.load(MODEL)  # Only load the trusted artifact in this repository.
    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    def metrics(prediction):
        return {
            "r2": round(float(r2_score(y_test, prediction)), 4),
            "mae": round(float(mean_absolute_error(y_test, prediction)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, prediction))), 2),
        }
    result = {
        "dataset_sha256": digest(DATA),
        "model_sha256": digest(MODEL),
        "train_rows": len(x_train), "test_rows": len(x_test),
        "split_random_state": 42,
        "baseline_median": metrics(baseline.predict(x_test)),
        "saved_gradient_boosting": metrics(model.predict(x_test)),
    }
    if result["saved_gradient_boosting"]["r2"] <= result["baseline_median"]["r2"]:
        raise AssertionError("Saved model did not beat the median baseline on the test split")
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

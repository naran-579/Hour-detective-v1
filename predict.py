from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.data import LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MIN_HOURS, MAX_HOURS = 0.1, 140.7
THREAD_COUNT = 1


def load_models():
    paths = sorted(MODEL_DIR.glob("distilled_catboost_*.json"))
    if not paths:
        raise FileNotFoundError(
            f"No distilled student models found in {MODEL_DIR}. "
            "Run distill.py on the Mac first."
        )
    models = []
    for path in paths:
        model = CatBoostRegressor()
        model.load_model(str(path))
        models.append(model)
    return models


def predict_hours(models, x):
    # The student models predict log1p(hours), so average on that scale.
    log_predictions = np.mean(
        [model.predict(x, thread_count=THREAD_COUNT) for model in models],
        axis=0,
    )
    predictions = np.expm1(log_predictions)
    return np.clip(predictions, MIN_HOURS, MAX_HOURS)


def main():
    test_path = ROOT / "test.csv"
    test = pd.read_csv(test_path)

    if "project_id" in test.columns:
        ids = test["project_id"]
    else:
        ids = pd.Series(range(len(test)), name="project_id")

    x = test.drop(columns=["project_id"] + LABEL_COLS, errors="ignore")
    x = build_features(x)
    predictions = predict_hours(load_models(), x)

    output = pd.DataFrame({"project_id": ids, "hours_spent": predictions})
    output.to_csv(ROOT / "predictions.csv", index=False)
    print(f"wrote predictions.csv with {len(output)} rows")


if __name__ == "__main__":
    main()

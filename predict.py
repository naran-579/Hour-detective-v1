from pathlib import Path

import numpy as np
import pandas as pd
from tabpfn import TabPFNRegressor

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "tabpfn-v3.5-fast-20260909.safetensors"
LABEL_COLS = ["hours_spent", "hours_bucket", "log_hours"]
MIN_HOURS, MAX_HOURS = 0.1, 140.7


def make_model(device):
    return TabPFNRegressor(
        model_path=str(MODEL_PATH),
        device=device,
        fit_mode="low_memory",
        memory_saving_mode=True,
        n_preprocessing_jobs=1,
    )


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    if "project_id" in test.columns:
        ids = test["project_id"]
    else:
        ids = pd.Series(range(len(test)), name="project_id")

    x_train = train.drop(
        columns=["project_id"] + LABEL_COLS,
        errors="ignore",
    )
    x_test = test.drop(columns=["project_id"], errors="ignore")
    x_test = x_test.reindex(columns=x_train.columns)

    y_train = np.log1p(train["hours_spent"].to_numpy())

    model = make_model(device="cpu")
    model.fit(x_train, y_train)
    predictions = np.expm1(model.predict(x_test))
    predictions = np.clip(predictions, MIN_HOURS, MAX_HOURS)

    output = pd.DataFrame(
        {
            "project_id": ids,
            "hours_spent": predictions,
        }
    )
    output.to_csv("predictions.csv", index=False)
    print(f"wrote predictions.csv with {len(output)} rows")


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNRegressor

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
MODEL_PATH = ROOT / "models" / "tabpfn-v3.5-fast-20260909.safetensors"


def make_model(device):
    return TabPFNRegressor(
        model_path=str(MODEL_PATH),
        device=device,
        fit_mode="low_memory",
        memory_saving_mode=True,
        n_preprocessing_jobs=1,
    )


def main():
    df = pd.read_csv(TRAIN_PATH)
    y = np.log1p(df["hours_spent"].to_numpy())
    x = df.drop(
        columns=["project_id", "hours_spent", "log_hours", "hours_bucket"]
    )
    buckets = df["hours_bucket"]

    oof = np.zeros(len(df))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, valid_idx) in enumerate(folds.split(x, buckets), start=1):
        model = make_model(device="mps")
        model.fit(x.iloc[train_idx], y[train_idx])
        oof[valid_idx] = model.predict(x.iloc[valid_idx])
        print(f"Finished fold {fold}")

    print(f"TabPFN CV RMSLE: {root_mean_squared_error(y, oof):.4f}")


if __name__ == "__main__":
    main()

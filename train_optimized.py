"""Train the best measured TabPFN-free CatBoost ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
ROOT_TRAIN_PATH = ROOT / "train.csv"
MODEL_DIR = ROOT / "models"
SEEDS = [42, 123, 456, 789]
ITERATIONS = 1050


def find_training_data():
    """Prefer Haggle's root-level train.csv, then use the local training folder."""
    for path in (ROOT_TRAIN_PATH, TRAIN_PATH):
        if path.exists():
            return path
    raise FileNotFoundError(
        "Training data not found. Looked for train.csv next to train_optimized.py "
        f"and at {TRAIN_PATH}."
    )


def main():
    train_path = find_training_data()
    print(f"Training data: {train_path.relative_to(ROOT)}")
    df = pd.read_csv(train_path)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    x = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for index, seed in enumerate(SEEDS):
        model = CatBoostRegressor(
            iterations=ITERATIONS,
            learning_rate=0.035,
            depth=8,
            l2_leaf_reg=8.0,
            loss_function="RMSE",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(x, y, cat_features=CAT_COLS, verbose=False)
        path = MODEL_DIR / f"optimized_catboost_{index}.json"
        model.save_model(str(path), format="json")
        print(f"saved {path.name}", flush=True)

    info = {
        "model_family": "CatBoostRegressor",
        "uses_tabpfn": False,
        "target": "log1p(hours_spent)",
        "seeds": SEEDS,
        "iterations": ITERATIONS,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "cv_rmsle_4_seed_oof": 0.65692,
        "cv_note": "Five-fold OOF estimate; not a leaderboard score.",
    }
    (MODEL_DIR / "optimized_model_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()

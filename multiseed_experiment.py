"""Five-seed OOF bagging for the strongest CPU-only CatBoost setup."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "training_data" / "train.csv"
OUT_DIR = ROOT / "models" / "optimization"
SEEDS = [42, 123, 456, 789, 999]
FOLDS = 5
ITERATIONS = 1050


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    buckets = df["hours_bucket"].astype(str).reset_index(drop=True)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    x = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=22)
    by_seed = np.zeros((len(df), len(SEEDS)), dtype=float)

    for seed_index, seed in enumerate(SEEDS):
        for fold, (train_idx, valid_idx) in enumerate(cv.split(x, buckets), 1):
            model = CatBoostRegressor(
                iterations=ITERATIONS,
                learning_rate=0.035,
                depth=8,
                l2_leaf_reg=8.0,
                loss_function="RMSE",
                random_seed=seed + fold * 1000,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
            model.fit(
                x.iloc[train_idx],
                y[train_idx],
                cat_features=CAT_COLS,
                verbose=False,
            )
            by_seed[valid_idx, seed_index] = model.predict(
                x.iloc[valid_idx], thread_count=1
            )
            fold_score = root_mean_squared_error(y[valid_idx], by_seed[valid_idx, seed_index])
            print(
                f"seed {seed_index + 1}/{len(SEEDS)}, fold {fold}/{FOLDS}: "
                f"RMSLE={fold_score:.4f}",
                flush=True,
            )
            del model
            gc.collect()

    for seed_index, seed in enumerate(SEEDS):
        print(
            f"seed={seed} OOF RMSLE="
            f"{root_mean_squared_error(y, by_seed[:, seed_index]):.5f}"
        )
    ensemble = by_seed.mean(axis=1)
    score = float(root_mean_squared_error(y, ensemble))
    print(f"5-seed ensemble OOF RMSLE={score:.5f}")

    previous = pd.read_csv(OUT_DIR / "oof_predictions.csv")
    legacy = np.load(OUT_DIR / "oof_base_and_nested.npz")["legacy"]
    nested = pd.read_csv(OUT_DIR / "nested_calibration_oof.csv")["raw_log_prediction"].to_numpy()
    for name, candidate in [("legacy25", legacy), ("nested1050", nested)]:
        scores = [
            float(root_mean_squared_error(y, (1 - w) * ensemble + w * candidate))
            for w in np.arange(0.0, 1.001, 0.1)
        ]
        index = int(np.argmin(scores))
        print(f"ensemble blend with {name}: w={index / 10:.1f}, RMSLE={scores[index]:.5f}")

    frame = pd.DataFrame(by_seed, columns=[f"seed_{seed}" for seed in SEEDS])
    frame.insert(0, "row_index", np.arange(len(df)))
    frame.insert(1, "hours_spent", df["hours_spent"].to_numpy())
    frame.insert(2, "hours_bucket", buckets.to_numpy())
    frame["ensemble"] = ensemble
    frame.to_csv(OUT_DIR / "oof_multiseed_depth8.csv", index=False)
    (OUT_DIR / "multiseed_metrics.json").write_text(
        json.dumps({"ensemble_oof_rmsle": score, "iterations": ITERATIONS}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

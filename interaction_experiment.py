"""Test a small set of explicit category interactions with nested OOF folds."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "training_data" / "train.csv"
OUT_DIR = ROOT / "models" / "optimization"
SEED = 22
ITERATIONS = 6000
PATIENCE = 120
INTERACTIONS = [
    "category_author_experience",
    "language_framework",
    "category_framework",
    "hosting_category",
    "cadence_author_experience",
]


def add_interactions(x):
    x = x.copy()
    specs = {
        "category_author_experience": ("project_category", "author_prior_projects"),
        "language_framework": ("primary_language", "framework"),
        "category_framework": ("project_category", "framework"),
        "hosting_category": ("hosting_type", "project_category"),
        "cadence_author_experience": ("commit_cadence", "author_prior_projects"),
    }
    for name, columns in specs.items():
        left = x[columns[0]].astype("string").fillna("unknown")
        right = x[columns[1]].astype("string").fillna("unknown")
        x[name] = (left + "::" + right).astype("category")
    return x


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    buckets = df["hours_bucket"].astype(str).reset_index(drop=True)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    x = add_interactions(
        build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    )
    cat_features = CAT_COLS + INTERACTIONS
    oof = np.zeros(len(df), dtype=float)
    best_iterations = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold, (train_idx, valid_idx) in enumerate(cv.split(x, buckets), 1):
        fold_buckets = buckets.iloc[train_idx].reset_index(drop=True)
        fit_idx, stop_idx = train_test_split(
            np.arange(len(train_idx)),
            test_size=0.15,
            random_state=SEED + fold,
            stratify=fold_buckets,
        )
        fold_x = x.iloc[train_idx].reset_index(drop=True)
        fold_y = y[train_idx]
        stopper = CatBoostRegressor(
            iterations=ITERATIONS,
            learning_rate=0.035,
            depth=8,
            l2_leaf_reg=8.0,
            loss_function="RMSE",
            random_seed=SEED + 100 * fold,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        stopper.fit(
            fold_x.iloc[fit_idx], fold_y[fit_idx], cat_features=cat_features,
            eval_set=(fold_x.iloc[stop_idx], fold_y[stop_idx]),
            early_stopping_rounds=PATIENCE, verbose=False,
        )
        iterations = max(1, stopper.get_best_iteration() + 1)
        best_iterations.append(iterations)
        del stopper

        model = CatBoostRegressor(
            iterations=iterations,
            learning_rate=0.035,
            depth=8,
            l2_leaf_reg=8.0,
            loss_function="RMSE",
            random_seed=SEED + 100 * fold,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(fold_x, fold_y, cat_features=cat_features, verbose=False)
        oof[valid_idx] = model.predict(x.iloc[valid_idx], thread_count=1)
        fold_score = root_mean_squared_error(y[valid_idx], oof[valid_idx])
        print(f"fold {fold}/5: iter={iterations}, RMSLE={fold_score:.4f}", flush=True)
        del model
        gc.collect()

    score = float(root_mean_squared_error(y, oof))
    previous = pd.read_csv(OUT_DIR / "oof_predictions.csv")
    base = previous["engineered_depth8"].to_numpy(dtype=float)
    blend_scores = {
        str(weight): float(root_mean_squared_error(y, (1 - weight) * base + weight * oof))
        for weight in [0.0, 0.25, 0.5, 0.75, 1.0]
    }
    metrics = {
        "interaction_oof_rmsle": score,
        "median_iterations": int(np.median(best_iterations)),
        "blend_with_engineered_depth8": blend_scores,
    }
    print("interaction results:", json.dumps(metrics, indent=2))
    output = previous.copy()
    output["engineered_interactions_depth8"] = oof
    output.to_csv(OUT_DIR / "oof_with_interactions.csv", index=False)
    (OUT_DIR / "interaction_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()

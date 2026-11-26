"""Nested OOF test of linear and isotonic calibration for log-hour predictions."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "training_data" / "train.csv"
OUT_DIR = ROOT / "models" / "optimization"
SEED = 22
OUTER_FOLDS = 5
INNER_FOLDS = 4
ITERATIONS = 1050


def model(seed):
    return CatBoostRegressor(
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


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    buckets = df["hours_bucket"].astype(str).reset_index(drop=True)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    x = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))

    raw_oof = np.zeros(len(df))
    linear_oof = np.zeros(len(df))
    isotonic_oof = np.zeros(len(df))
    slopes = []
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)

    for outer_fold, (outer_train, outer_valid) in enumerate(outer.split(x, buckets), 1):
        x_train = x.iloc[outer_train].reset_index(drop=True)
        y_train = y[outer_train]
        b_train = buckets.iloc[outer_train].reset_index(drop=True)
        inner_oof = np.zeros(len(outer_train))
        inner = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED + 100 * outer_fold,
        )

        for inner_fold, (fit_idx, valid_idx) in enumerate(inner.split(x_train, b_train), 1):
            estimator = model(SEED + 1000 * outer_fold + inner_fold)
            estimator.fit(
                x_train.iloc[fit_idx],
                y_train[fit_idx],
                cat_features=CAT_COLS,
                verbose=False,
            )
            inner_oof[valid_idx] = estimator.predict(
                x_train.iloc[valid_idx], thread_count=1
            )
            del estimator
            gc.collect()

        # Outer prediction is from a model trained on all outer-training rows.
        estimator = model(SEED + 50_000 + outer_fold)
        estimator.fit(x_train, y_train, cat_features=CAT_COLS, verbose=False)
        outer_pred = estimator.predict(x.iloc[outer_valid], thread_count=1)
        raw_oof[outer_valid] = outer_pred
        linear = LinearRegression().fit(inner_oof.reshape(-1, 1), y_train)
        isotonic = IsotonicRegression(out_of_bounds="clip").fit(inner_oof, y_train)
        linear_oof[outer_valid] = linear.predict(outer_pred.reshape(-1, 1))
        isotonic_oof[outer_valid] = isotonic.predict(outer_pred)
        slopes.append(float(linear.coef_[0]))
        fold_raw = root_mean_squared_error(y[outer_valid], outer_pred)
        fold_iso = root_mean_squared_error(y[outer_valid], isotonic_oof[outer_valid])
        print(
            f"outer {outer_fold}/{OUTER_FOLDS}: raw={fold_raw:.4f}, "
            f"isotonic={fold_iso:.4f}, affine slope={linear.coef_[0]:.3f}",
            flush=True,
        )
        del estimator
        gc.collect()

    metrics = {
        "raw_rmsle": float(root_mean_squared_error(y, raw_oof)),
        "linear_rmsle": float(root_mean_squared_error(y, linear_oof)),
        "isotonic_rmsle": float(root_mean_squared_error(y, isotonic_oof)),
        "outer_affine_slopes": slopes,
    }
    print("Nested OOF calibration metrics:", metrics)
    frame = pd.DataFrame({
        "hours_spent": df["hours_spent"],
        "hours_bucket": buckets,
        "raw_log_prediction": raw_oof,
        "linear_log_prediction": linear_oof,
        "isotonic_log_prediction": isotonic_oof,
    })
    frame.to_csv(OUT_DIR / "nested_calibration_oof.csv", index=False)
    (OUT_DIR / "nested_calibration_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

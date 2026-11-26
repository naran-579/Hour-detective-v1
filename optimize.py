"""CPU-only CatBoost search for Hour Detective.

This script runs comparable five-fold experiments and saves only OOF metrics
and predictions under models/optimization/. It does not use TabPFN.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import BOOL_COLS, CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
OUTPUT_DIR = ROOT / "models" / "optimization"
SEED = 22
FOLDS = 5
MAX_ITERATIONS = 6000
EARLY_STOPPING_ROUNDS = 120


def original_features(raw_x):
    """Recreate the feature representation used by the saved baseline models."""
    x = raw_x.copy()
    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")
    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown").astype("category")
    return x


def sample_weights(buckets, tail=False):
    if not tail:
        return np.ones(len(buckets), dtype=float)
    weights = buckets.map({"<10": 1.0, "10-30": 1.0, "30-100": 1.75, "100+": 3.0})
    weights = weights.to_numpy(dtype=float)
    return weights / weights.mean()


def make_model(depth, l2, seed):
    return CatBoostRegressor(
        iterations=MAX_ITERATIONS,
        learning_rate=0.035,
        depth=depth,
        l2_leaf_reg=l2,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
    )


def run_variant(name, x, y, buckets, config):
    oof = np.zeros(len(y), dtype=float)
    best_iterations = []
    fold_scores = []
    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    for fold, (train_idx, valid_idx) in enumerate(outer.split(x, buckets), start=1):
        fold_buckets = buckets.iloc[train_idx].reset_index(drop=True)
        local_fit, local_stop = train_test_split(
            np.arange(len(train_idx)),
            test_size=0.15,
            random_state=SEED + fold,
            stratify=fold_buckets,
        )
        fold_x = x.iloc[train_idx].reset_index(drop=True)
        fold_y = y[train_idx]
        fold_weights = sample_weights(fold_buckets, config["tail_weighted"])

        stopper = make_model(config["depth"], config["l2"], SEED + 100 * fold)
        stopper.fit(
            fold_x.iloc[local_fit],
            fold_y[local_fit],
            sample_weight=fold_weights[local_fit],
            cat_features=CAT_COLS,
            eval_set=(fold_x.iloc[local_stop], fold_y[local_stop]),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False,
        )
        iterations = max(1, stopper.get_best_iteration() + 1)
        best_iterations.append(iterations)
        del stopper

        # Refit on the entire outer-training fold at the selected iteration.
        model = CatBoostRegressor(
            iterations=iterations,
            learning_rate=0.035,
            depth=config["depth"],
            l2_leaf_reg=config["l2"],
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=SEED + 100 * fold,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(
            fold_x,
            fold_y,
            sample_weight=fold_weights,
            cat_features=CAT_COLS,
            verbose=False,
        )
        oof[valid_idx] = model.predict(x.iloc[valid_idx], thread_count=1)
        fold_score = root_mean_squared_error(y[valid_idx], oof[valid_idx])
        fold_scores.append(float(fold_score))
        print(
            f"{name}: fold {fold}/{FOLDS}, iter={iterations}, "
            f"RMSLE={fold_score:.4f}",
            flush=True,
        )
        del model
        gc.collect()

    score = float(root_mean_squared_error(y, oof))
    result = {
        "rmsle": score,
        "fold_rmsle": fold_scores,
        "median_iterations": int(np.median(best_iterations)),
        "oof": oof,
    }
    print(f"{name}: overall OOF RMSLE={score:.5f}", flush=True)
    return result


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")
    df = pd.read_csv(TRAIN_PATH).reset_index(drop=True)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    buckets = df["hours_bucket"].reset_index(drop=True).astype(str)
    raw_x = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")
    features = {
        "original_depth6": (original_features(raw_x), {"depth": 6, "l2": 3.0, "tail_weighted": False}),
        "engineered_depth6": (build_features(raw_x), {"depth": 6, "l2": 3.0, "tail_weighted": False}),
        "engineered_tail_weighted": (build_features(raw_x), {"depth": 6, "l2": 3.0, "tail_weighted": True}),
        "engineered_depth8": (build_features(raw_x), {"depth": 8, "l2": 8.0, "tail_weighted": False}),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    oof_columns = {
        "row_index": np.arange(len(df)),
        "hours_spent": df["hours_spent"].to_numpy(dtype=float),
        "hours_bucket": buckets.to_numpy(),
    }
    for name, (x, config) in features.items():
        result = run_variant(name, x, y, buckets, config)
        results[name] = {k: v for k, v in result.items() if k != "oof"}
        oof_columns[name] = result["oof"]

    oof_df = pd.DataFrame(oof_columns)
    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\nOOF RMSLE by variant:")
    for name, result in sorted(results.items(), key=lambda pair: pair[1]["rmsle"]):
        print(f"  {name}: {result['rmsle']:.5f}")

    # Try simple OOF blends. The selected blend is a tuning result, not an
    # unbiased final estimate; this is for ranking the candidate models only.
    print("\nOOF blend sweep (diagnostic/tuning scores):")
    names = list(results)
    predictions = {name: oof_columns[name] for name in names}
    for left, right in [("original_depth6", "engineered_depth6"),
                        ("engineered_depth6", "engineered_tail_weighted"),
                        ("engineered_depth6", "engineered_depth8")]:
        for weight in [0.25, 0.5, 0.75]:
            blend = (1 - weight) * predictions[left] + weight * predictions[right]
            score = root_mean_squared_error(y, blend)
            print(f"  {left} + {weight:.2f}*({right}-{left}): {score:.5f}")


if __name__ == "__main__":
    main()

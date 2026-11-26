"""Cross-validated test of using hour-bucket probabilities as a correction."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "training_data" / "train.csv"
OOF_PATH = ROOT / "models" / "optimization" / "oof_predictions.csv"
OUT_DIR = ROOT / "models" / "optimization"
SEED = 22
FOLDS = 5
BUCKETS = ["<10", "10-30", "30-100", "100+"]


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    previous = pd.read_csv(OOF_PATH)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    buckets = df["hours_bucket"].astype(str).reset_index(drop=True)
    x = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    base = previous["engineered_depth8"].to_numpy(dtype=float)
    bucket_expected = np.zeros(len(df), dtype=float)
    bucket_probs = np.zeros((len(df), len(BUCKETS)), dtype=float)

    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_idx, valid_idx) in enumerate(outer.split(x, buckets), start=1):
        train_buckets = buckets.iloc[train_idx].reset_index(drop=True)
        fit_idx, stop_idx = train_test_split(
            np.arange(len(train_idx)),
            test_size=0.15,
            random_state=SEED + fold,
            stratify=train_buckets,
        )
        train_x = x.iloc[train_idx].reset_index(drop=True)
        classifier = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=8.0,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=SEED + 2000 + fold,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        classifier.fit(
            train_x.iloc[fit_idx],
            train_buckets.iloc[fit_idx],
            cat_features=CAT_COLS,
            eval_set=(train_x.iloc[stop_idx], train_buckets.iloc[stop_idx]),
            early_stopping_rounds=120,
            verbose=False,
        )
        iterations = max(1, classifier.get_best_iteration() + 1)
        del classifier

        classifier = CatBoostClassifier(
            iterations=iterations,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=8.0,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=SEED + 2000 + fold,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        classifier.fit(
            train_x,
            train_buckets,
            cat_features=CAT_COLS,
            verbose=False,
        )
        raw = classifier.predict_proba(x.iloc[valid_idx], thread_count=1)
        aligned = np.zeros((len(valid_idx), len(BUCKETS)), dtype=float)
        for source_col, label in enumerate(classifier.classes_):
            aligned[:, BUCKETS.index(str(label))] = raw[:, source_col]
        fold_means = np.array([
            y[train_idx][train_buckets.to_numpy() == label].mean()
            for label in BUCKETS
        ])
        bucket_probs[valid_idx] = aligned
        bucket_expected[valid_idx] = aligned @ fold_means
        print(f"fold {fold}/{FOLDS}: classifier iter={iterations}", flush=True)
        del classifier
        gc.collect()

    print("\nOOF RMSLE sweep (beta blends bucket expectation into regression):")
    results = {}
    for beta in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]:
        prediction = (1.0 - beta) * base + beta * bucket_expected
        score = float(root_mean_squared_error(y, prediction))
        results[str(beta)] = score
        print(f"  beta={beta:.2f}: {score:.5f}")

    best_beta = min(results, key=lambda beta: results[beta])
    corrected = (1.0 - float(best_beta)) * base + float(best_beta) * bucket_expected
    print(f"Best beta={best_beta}; RMSLE={results[best_beta]:.5f}")
    print("Bucket probabilities by actual class:")
    for label in BUCKETS:
        mask = buckets.to_numpy() == label
        print(
            f"  {label}: n={int(mask.sum())}, "
            f"mean predicted P(100+)={bucket_probs[mask, BUCKETS.index('100+')].mean():.4f}, "
            f"log residual={np.mean(y[mask] - corrected[mask]):.4f}"
        )

    oof = previous.copy()
    oof["bucket_expected_log"] = bucket_expected
    for col, label in enumerate(BUCKETS):
        oof[f"p_bucket_{label}"] = bucket_probs[:, col]
    oof.to_csv(OUT_DIR / "oof_bucket_blend.csv", index=False)
    (OUT_DIR / "bucket_blend_metrics.json").write_text(
        json.dumps({"scores": results, "best_beta": float(best_beta)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

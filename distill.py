

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from tabpfn import TabPFNRegressor

from src.data import CAT_COLS, LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
MODEL_DIR = ROOT / "models"
TEACHER_PATH = MODEL_DIR / "tabpfn-v3.5-fast-20260909.safetensors"

SEED = 22
OUTER_FOLDS = 5
TEACHER_FOLDS = 5
STUDENT_SEEDS = [42, 123, 456, 789, 999]
TEACHER_BLEND_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.93, 1.0]
MAX_ITERATIONS = 2000


def choose_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_teacher(device, seed):
    return TabPFNRegressor(
        model_path=str(TEACHER_PATH),
        device=device,
        fit_mode="low_memory",
        memory_saving_mode=True,
        n_preprocessing_jobs=1,
        random_state=seed,
    )


def fit_teacher_oof(x, y, buckets, seed, device):
    """Predict each row using a TabPFN fit that excludes that row."""
    folds = StratifiedKFold(
        n_splits=TEACHER_FOLDS,
        shuffle=True,
        random_state=seed,
    )
    oof = np.zeros(len(x), dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(folds.split(x, buckets), start=1):
        teacher = make_teacher(device, seed + fold)
        teacher.fit(x.iloc[train_idx], y[train_idx])
        oof[valid_idx] = teacher.predict(x.iloc[valid_idx])
        del teacher
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    return oof


def make_student(iterations, seed):
    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        verbose=0,
        allow_writing_files=False,
    )


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")
    if not TEACHER_PATH.exists():
        raise FileNotFoundError(
            f"TabPFN checkpoint not found: {TEACHER_PATH}. "
            "Download it after accepting its license and place it in models/."
        )

    df = pd.read_csv(TRAIN_PATH)
    y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    buckets = df["hours_bucket"].reset_index(drop=True)
    raw_x = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")
    raw_x = raw_x.reset_index(drop=True)
    student_x = build_features(raw_x)

    device = choose_device()
    print(f"TabPFN teacher device: {device}")
    print(
        "CV fits TabPFN only inside each outer training fold, "
        "so outer validation rows cannot influence student targets."
    )

    outer = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )
    oof_by_weight = {
        weight: np.zeros(len(df), dtype=float)
        for weight in TEACHER_BLEND_WEIGHTS
    }
    best_iterations = {weight: [] for weight in TEACHER_BLEND_WEIGHTS}

    for outer_fold, (outer_train, outer_valid) in enumerate(
        outer.split(raw_x, buckets), start=1
    ):
        print(f"Outer fold {outer_fold}/{OUTER_FOLDS}: fitting teacher targets")
        fold_x = raw_x.iloc[outer_train].reset_index(drop=True)
        fold_buckets = buckets.iloc[outer_train].reset_index(drop=True)
        fold_y = y[outer_train]
        teacher_oof = fit_teacher_oof(
            fold_x,
            fold_y,
            fold_buckets,
            seed=SEED + 100 * outer_fold,
            device=device,
        )

        fold_student_x = student_x.iloc[outer_train].reset_index(drop=True)
        outer_valid_x = student_x.iloc[outer_valid]
        fit_local, early_stop_local = train_test_split(
            np.arange(len(outer_train)),
            test_size=0.15,
            random_state=SEED + outer_fold,
            stratify=fold_buckets,
        )

        for weight in TEACHER_BLEND_WEIGHTS:
            blended_y = (1.0 - weight) * fold_y + weight * teacher_oof
            student = make_student(MAX_ITERATIONS, SEED + outer_fold)
            student.fit(
                fold_student_x.iloc[fit_local],
                blended_y[fit_local],
                cat_features=CAT_COLS,
                eval_set=(
                    fold_student_x.iloc[early_stop_local],
                    blended_y[early_stop_local],
                ),
                early_stopping_rounds=50,
                verbose=False,
            )
            oof_by_weight[weight][outer_valid] = student.predict(
                outer_valid_x,
                thread_count=1,
            )
            best_iterations[weight].append(
                max(1, student.get_best_iteration() + 1)
            )
            del student

        del teacher_oof
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    scores = {
        weight: float(root_mean_squared_error(y, predictions))
        for weight, predictions in oof_by_weight.items()
    }
    print("Nested-teacher CV RMSLE by TabPFN target weight:")
    for weight, score in scores.items():
        print(f"  weight={weight:.2f}: {score:.4f}")

    best_weight = min(scores, key=scores.get)
    final_iterations = int(np.median(best_iterations[best_weight]))
    print(
        f"Selected weight={best_weight:.2f}; "
        f"final CatBoost iterations={final_iterations}"
    )
    print(
        "The selected CV score was used to choose the blend weight, "
        "so treat it as a tuning score rather than an unbiased final estimate."
    )

    print("Generating full-data OOF teacher targets for final students")
    full_teacher_oof = fit_teacher_oof(
        raw_x,
        y,
        buckets,
        seed=SEED + 10_000,
        device=device,
    )
    final_y = (1.0 - best_weight) * y + best_weight * full_teacher_oof

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for model_index, seed in enumerate(STUDENT_SEEDS):
        student = make_student(final_iterations, seed)
        student.fit(
            student_x,
            final_y,
            cat_features=CAT_COLS,
            verbose=False,
        )
        model_path = MODEL_DIR / f"distilled_catboost_{model_index}.json"
        student.save_model(str(model_path), format="json")
        print(f"Saved {model_path.name}")
        del student

    info = {
        "teacher": "TabPFN-3.5-Fast",
        "student": "CatBoostRegressor",
        "target": "log1p(hours_spent)",
        "teacher_blend_weight": best_weight,
        "student_iterations": final_iterations,
        "nested_teacher_cv_rmsle_by_weight": {
            str(weight): score for weight, score in scores.items()
        },
    }
    (MODEL_DIR / "distill_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Distillation complete. predict.py now uses only the CatBoost students.")


if __name__ == "__main__":
    main()

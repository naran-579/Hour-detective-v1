"""Train the 8 direct models into models/ (~5-7 min). Uses training_data/train.csv only.

Run `python train_models.py --cv` to also print an honest 2-fold CV RMSLE
(every model is refit per fold, roughly tripling total runtime).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from src.data import LABEL_COLS, CAT_COLS, build_features
from src.features2 import build_features2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"
W_CB, W_D = 0.7, 0.3
MIN_HOURS, MAX_HOURS = 0.1, 140.7


def build_xy(df):
    y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    x1 = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    x2 = build_features2(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
    x2c = x2.copy()
    for c in x2c.columns:
        if str(x2c[c].dtype) == "category":
            x2c[c] = x2c[c].astype("category")
    cats2 = [c for c in x2c.columns if str(x2c[c].dtype) == "category"]
    return x1, x2c, cats2, y_log


def fit_all(x1, x2c, cats2, y_log, save_dir=None):
    """Fit the 8-model blend; optionally save into save_dir. Returns (cbs, xs, ls)."""
    cbs = []
    for s in (42, 123, 456, 789):
        m = CatBoostRegressor(iterations=1050, learning_rate=0.035, depth=8, l2_leaf_reg=8.0,
                              loss_function="RMSE", random_seed=s, verbose=False,
                              allow_writing_files=False, thread_count=4)
        m.fit(x1, y_log, cat_features=CAT_COLS, verbose=False)
        if save_dir is not None:
            m.save_model(str(save_dir / f"cb_{s}.cbm"))
        cbs.append(m)
    print("catboost x4 done", flush=True)

    y_noisy = y_log + np.random.default_rng(0).normal(0, 0.20, len(y_log))
    xs, ls = [], []
    for s in (42, 123):
        mx = xgb.XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=6, subsample=0.7,
                              colsample_bytree=0.8, reg_lambda=10.0, enable_categorical=True,
                              tree_method="hist", random_state=s, n_jobs=3)
        mx.fit(x2c, y_noisy)
        if save_dir is not None:
            mx.save_model(str(save_dir / f"d02_xgb_{s}.json"))
        xs.append(mx)

        ml = lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=31, subsample=0.7,
                               subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                               reg_lambda=10.0, random_state=s, n_jobs=3, verbose=-1)
        ml.fit(x2c, y_noisy, categorical_feature=cats2)
        if save_dir is not None:
            ml.booster_.save_model(str(save_dir / f"d02_lgb_{s}.txt"))
        ls.append(ml)
        print(f"d02 seed {s} done", flush=True)
    return cbs, xs, ls


def blend_log_pred(models, x1, x2c):
    cbs, xs, ls = models
    cb_pred = np.mean([m.predict(x1) for m in cbs], axis=0)
    d_pred = 0.5 * np.mean([m.predict(x2c) for m in xs], axis=0) + \
             0.5 * np.mean([m.predict(x2c) for m in ls], axis=0)
    return W_CB * cb_pred + W_D * d_pred


def main():
    run_cv = "--cv" in sys.argv
    df = pd.read_csv(ROOT / "training_data" / "train.csv")
    x1, x2c, cats2, y_log = build_xy(df)

    OUT.mkdir(exist_ok=True)
    print("training 8 models on full train.csv ...", flush=True)
    fit_all(x1, x2c, cats2, y_log, save_dir=OUT)
    print("all 8 models trained and saved to models/", flush=True)

    if run_cv:
        from sklearn.model_selection import KFold
        oof = np.zeros(len(df))
        kf = KFold(n_splits=2, shuffle=True, random_state=0)
        for fold, (tr, va) in enumerate(kf.split(df), 1):
            print(f"cv fold {fold}/2: training 8 models on {len(tr)} rows ...", flush=True)
            models = fit_all(x1.iloc[tr], x2c.iloc[tr], cats2, y_log[tr])
            oof[va] = blend_log_pred(models, x1.iloc[va], x2c.iloc[va])
        preds = np.clip(np.expm1(oof), MIN_HOURS, MAX_HOURS)
        rmsle = float(np.sqrt(np.mean((np.log1p(preds) - y_log) ** 2)))
        print(f"2-fold CV RMSLE (honest out-of-fold, all 4500 rows): {rmsle:.4f}", flush=True)


if __name__ == "__main__":
    main()

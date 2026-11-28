import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from src.data import LABEL_COLS
from src.features2 import build_features2
from src.features5 import build_features5

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"
W_CB, W_D = 0.45, 0.55
MIN_HOURS, MAX_HOURS = 0.1, 140.7
CB_NOISE_SDS = (0.10, 0.20, 0.30)
CB_SEEDS = (42, 123)


def build_xy(df):
    y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    raw = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")
    x2 = build_features2(raw)
    x2c = x2.copy()
    for c in x2c.columns:
        if str(x2c[c].dtype) == "category":
            x2c[c] = x2c[c].astype("category")
    cats2 = [c for c in x2c.columns if str(x2c[c].dtype) == "category"]
    x5 = build_features5(raw)
    for c in x5.columns:
        if str(x5[c].dtype) == "category":
            x5[c] = x5[c].astype("category")
    return x2c, cats2, x5, y_log


def noise_filter(x2c, y_log):
    from sklearn.model_selection import KFold
    oof = np.zeros(len(y_log))
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    for tr, va in kf.split(x2c):
        mx = xgb.XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.7,
                              colsample_bytree=0.8, reg_lambda=10.0, enable_categorical=True,
                              tree_method="hist", random_state=42, n_jobs=3)
        mx.fit(x2c.iloc[tr], y_log[tr])
        oof[va] = mx.predict(x2c.iloc[va])
    
    resid = np.abs(y_log - oof)
    hours = np.expm1(y_log)
    tail = hours >= 60
    body = ~tail
    keep_cb = np.where(resid <= np.quantile(resid, 0.95))[0]
    keep_d = np.where((body & (resid <= np.quantile(resid[body], 0.92))) |
                      (tail & (resid <= np.quantile(resid[tail], 0.92))))[0]
    return keep_cb, keep_d
    


def fit_all(x2c, cats2, x5, y_log, keep_cb, keep_d, save_dir=None):
    cbs = []
    for sd in CB_NOISE_SDS:
        t = y_log + np.random.default_rng(0).normal(0, sd, len(y_log))
        for s in CB_SEEDS:
            m = CatBoostRegressor(iterations=1200, learning_rate=0.05, depth=6, l2_leaf_reg=8.0,
                                  loss_function="RMSE", random_seed=s, verbose=False,
                                  allow_writing_files=False, thread_count=4)
            m.fit(x2c.iloc[keep_cb], t[keep_cb], cat_features=cats2, verbose=False)
            if save_dir is not None:
                m.save_model(str(save_dir / f"cb6_{int(sd * 100)}_{s}.cbm"))
            cbs.append(m)
    print("catboost x6 done", flush=True)

    y_noisy = y_log + np.random.default_rng(0).normal(0, 0.20, len(y_log))
    xs, ls = [], []
    for s in CB_SEEDS:
        mx = xgb.XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=6, subsample=0.7,
                              colsample_bytree=0.8, reg_lambda=10.0, enable_categorical=True,
                              tree_method="hist", random_state=s, n_jobs=3)
        mx.fit(x5.iloc[keep_d], y_noisy[keep_d])
        if save_dir is not None:
            mx.save_model(str(save_dir / f"v5xgb_{s}.json"))
        xs.append(mx)

        ml = lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=31, subsample=0.7,
                               subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                               reg_lambda=10.0, random_state=s, n_jobs=3, verbose=-1)
        ml.fit(x5.iloc[keep_d], y_noisy[keep_d], categorical_feature=cats2)
        if save_dir is not None:
            ml.booster_.save_model(str(save_dir / f"v5lgb_{s}.txt"))
        ls.append(ml)
        print(f"v5 arm seed {s} done", flush=True)
    return cbs, xs, ls


def blend_log_pred(models, x2c, x5):
    cbs, xs, ls = models
    cb_pred = np.mean([m.predict(x2c) for m in cbs], axis=0)
    d_pred = 0.5 * np.mean([m.predict(x5) for m in xs], axis=0) + \
             0.5 * np.mean([m.predict(x5) for m in ls], axis=0)
    return W_CB * cb_pred + W_D * d_pred


def main():
    run_cv = "--cv" in sys.argv
    df = pd.read_csv(ROOT / "training_data" / "train.csv")
    x2c, cats2, x5, y_log = build_xy(df)

    OUT.mkdir(exist_ok=True)
    print("computing noise filter on full train.csv ...", flush=True)
    keep_cb, keep_d = noise_filter(x2c, y_log)
    print(f"filter keeps {len(keep_cb)} rows (cb arm), {len(keep_d)} rows (xgb/lgb arm)", flush=True)
    print("training 10 models on full train.csv ...", flush=True)
    fit_all(x2c, cats2, x5, y_log, keep_cb, keep_d, save_dir=OUT)
    print("all 10 models trained and saved to models/", flush=True)

    if run_cv:
        from sklearn.model_selection import KFold
        oof = np.zeros(len(df))
        kf = KFold(n_splits=2, shuffle=True, random_state=0)
        for fold, (tr, va) in enumerate(kf.split(df), 1):
            print(f"cv fold {fold}/2: filter + train 10 models on {len(tr)} rows ...", flush=True)
            kcb, kd = noise_filter(x2c.iloc[tr], y_log[tr])
            models = fit_all(x2c.iloc[tr], cats2, x5.iloc[tr], y_log[tr], kcb, kd)
            oof[va] = blend_log_pred(models, x2c.iloc[va], x5.iloc[va])
        preds = np.clip(np.expm1(oof), MIN_HOURS, MAX_HOURS)
        rmsle = float(np.sqrt(np.mean((np.log1p(preds) - y_log) ** 2)))
        print(f"2-fold CV RMSLE (honest out-of-fold, all 4500 rows): {rmsle:.4f}", flush=True)


if __name__ == "__main__":
    main()

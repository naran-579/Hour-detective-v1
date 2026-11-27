from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

from src.data import LABEL_COLS, CAT_COLS, build_features
from src.features2 import build_features2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "training_data" / "train.csv")
y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
x1 = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
x2 = build_features2(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
x2c = x2.copy()
for c in x2c.columns:
    if str(x2c[c].dtype) == "category":
        x2c[c] = x2c[c].astype("category")

CATS2 = [c for c in x2c.columns if str(x2c[c].dtype)=="category"]

for s in (42, 123, 546, 789):
    m = CatBoostRegressor(iterations=1050, learning_rate=0.035, depth = 8, l2_leaf_reg=8.0, loss_function="RMSE", random_seed=s, verbose = False, allow_writing_files=False, thread_count=4)
    m.fit(x1, y_log, cat_features=CAT_COLS, verbose=False)
    m.save_model(str(OUT / f"cb_{s}.cbm"))
    print (f"cb_{s} done", flush=True)


y_noisy = y_log + np.random.default_rng(0).normal(0, 0.20, len(y_log))

for s in (42, 123):
    mx = xgb.XGBRegressor(n_estimators=2500, learning_rate = 0.03, num_leaves=31, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, min_child_samples=10, reg_lambda = 10.0, random_state=s, n_jobs=3, verbose=-1)

    mx.fit(x2c, y_noisy)
    mx.save_model(str(OUT / f"d02_xgb_{s}.json"))

    ml = lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=31, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, min_child_samples=10, reg_lambda=10.0, random_state=s,n_jobs=3, verbose=-1)
    ml.fit(x2c, y_noisy, categorical_feature=CATS2)
    ml.booster_.save_model(str(OUT / f"d02_lgb_{s}.txt"))
    print(f"d02 seed {s} done", flush=True)


Print("all 8 models trained and saved", flush=True)
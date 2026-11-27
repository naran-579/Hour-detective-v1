import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from src.features2 import build_features2
from src.data import LABEL_COLS

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
MODEL_DIR = ROOT / "models_final"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(TRAIN_PATH)
y_soft = np.load(ROOT / "teacher_oof_bagged.npy")
x2 = build_features2(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
x2c = x2.copy()

for c in x2c.columns:
    if str(x2c[c].dtype) == "category":
        x2c[c] = x2c[c].astype("category")

CATS = [c for c in x2c.columns if str(x2c[c].dtype) == "category"]


def noisy(sigma):
    if sigma == 0:
        return y_soft
    return y_soft + np.random.default_rng(0).normal(0, sigma, len(y_soft))


VARIANTS = [("base", 0.0), ("n01", 0.10), ("n02", 0.20), ("n03", 0.30)]

for tag, sigma in VARIANTS:
    target = noisy(sigma)
    for seed in (42, 123):
        mx = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=1.0, enable_categorical=True,
                              tree_method="hist", random_state=seed, n_jobs=2)
        mx.fit(x2c, target)
        mx.save_model(str(MODEL_DIR / f"student_xgb_{tag}_{seed}.json"))

        ml = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=31, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                               random_state=seed, n_jobs=2, verbose=-1)
        ml.fit(x2c, target, categorical_feature=CATS)
        ml.booster_.save_model(str(MODEL_DIR / f"student_lgb_{tag}_{seed}.txt"))
        print(f"Saved {tag} seed {seed}", flush=True)

(MODEL_DIR / "info.json").write_text(json.dumps({
    "config": "soup_1500",
    "models": "4 target variants (teacher bagged OOF + gaussian noise sigma 0.10/0.20/0.30) x (xgb d4 + lgb 31 leaves) x seeds 42/123 = 16 models, equal-weight average",
    "n_iters": 1500,
    "target": "bagged teacher OOF, per-variant gaussian noise",
    "seeds": [42, 123],
    "trained_on": "full 4500-row train.csv",
}, indent=2) + "\n")

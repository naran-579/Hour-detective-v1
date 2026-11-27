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
y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
rng = np.random.default_rng(0)
y_noisy = y + rng.normal(0, 0.20, len(y))

tab = np.load(ROOT / "tabpfn_oof_x1.npy")
target = 0.5 * y_noisy + 0.5 * tab

x2 = build_features2(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
x2c = x2.copy()

for c in x2c.columns:
    if str(x2c[c].dtype) == "category":
        x2c[c] = x2c[c].astype("category")

CATS = [c for c in x2c.columns if str(x2c[c].dtype) == "category"]

for seed in (42, 123):
    mx = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=1.0, enable_categorical=True,
                          tree_method="hist", random_state=seed, n_jobs=2)
    mx.fit(x2c, target)
    mx.save_model(str(MODEL_DIR / f"student_xgb_{seed}.json"))

    ml = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=31, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                           random_state=seed, n_jobs=2, verbose=-1)
    ml.fit(x2c, target, categorical_feature=CATS)
    ml.booster_.save_model(str(MODEL_DIR / f"student_lgb_{seed}.txt"))
    print(f"Saved seed {seed}", flush=True)

(MODEL_DIR / "info.json").write_text(json.dumps({
    "model": "TabPFN-distilled tree ensemble (tabdist 0.5)",
    "config": "tabdist_n02",
    "models": "2x xgb d4 + 2x lgb 31 leaves (features2), distilled from mixed target 0.5*(log1p(hours)+N(0,0.2)) + 0.5*TabPFN-v2 OOF (tabpfn==2.2.1, 5-fold seed 22, v1 features)",
    "blend": "predict.py: mean of xgb-seed-mean and lgb-seed-mean",
    "n_iters": 1500,
    "lr": 0.05,
    "xgb": {"max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "lgb": {"num_leaves": 31, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_samples": 20},
    "target": "0.5 * (log1p(hours) + gaussian noise sigma 0.20, rng seed 0) + 0.5 * tabpfn_oof_x1.npy",
    "seeds": [42, 123],
    "trained_on": "full 4500-row train.csv",
    "attribution": "Built with PriorLabs-TabPFN (tabpfn==2.2.1, Prior Labs License v1.1 — see THIRD_PARTY_LICENSES.md)",
    "holdout_context": "tabdist(0.5) mean over two disjoint 450-row holdouts (seeds 555/777): 0.6365 (a 0.6152 / b 0.6578)",
}, indent=2) + "\n")

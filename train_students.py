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

target = np.load(ROOT / "tabpfn_oof_x1.npy")

x2 = build_features2(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))
x2c = x2.copy()

for c in x2c.columns:
    if str(x2c[c].dtype) == "category":
        x2c[c] = x2c[c].astype("category")

CATS = [c for c in x2c.columns if str(x2c[c].dtype) == "category"]

for seed in (42, 123):
    mx = xgb.XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=6, subsample=0.7,
                          colsample_bytree=0.8, reg_lambda=10.0, enable_categorical=True,
                          tree_method="hist", random_state=seed, n_jobs=2)
    mx.fit(x2c, target)
    mx.save_model(str(MODEL_DIR / f"student_xgb_{seed}.json"))

    ml = lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=31, subsample=0.7,
                           subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                           reg_lambda=10.0, random_state=seed, n_jobs=2, verbose=-1)
    ml.fit(x2c, target, categorical_feature=CATS)
    ml.booster_.save_model(str(MODEL_DIR / f"student_lgb_{seed}.txt"))
    print(f"Saved seed {seed}", flush=True)

(MODEL_DIR / "info.json").write_text(json.dumps({
    "model": "TabPFN-distilled tree ensemble (teacher-only curriculum)",
    "config": "stage1only_cfg50",
    "models": "2x xgb d6 2500it + 2x lgb 31 leaves (features2), distilled from pure TabPFN-v2 OOF (tabpfn==2.2.1, 5-fold seed 22, v1 features)",
    "blend": "predict.py: mean of xgb-seed-mean and lgb-seed-mean",
    "n_iters": 2500,
    "lr": 0.03,
    "xgb": {"max_depth": 6, "subsample": 0.7, "colsample_bytree": 0.8, "reg_lambda": 10.0},
    "lgb": {"num_leaves": 31, "subsample": 0.7, "colsample_bytree": 0.8, "min_child_samples": 10},
    "target": "tabpfn_oof_x1.npy (pure teacher, no true-label mixing)",
    "seeds": [42, 123],
    "trained_on": "full 4500-row train.csv",
    "attribution": "Built with PriorLabs-TabPFN (tabpfn==2.2.1, Prior Labs License v1.1 — see THIRD_PARTY_LICENSES.md)",
    "context": "in-classroom holdout mean (a/b): 0.6472; leave-one-category-out exam (n=4284): 0.6624 — best of all tested curricula out-of-group",
}, indent=2) + "\n")

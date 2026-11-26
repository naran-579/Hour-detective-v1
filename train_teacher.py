from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import nnls
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from src.features2 import build_features2
from src.data import LABEL_COLS, CAT_COLS, build_features

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"

SEEDS8 = [42, 123, 456, 789, 7, 99, 2024, 555]

df = pd.read_csv(TRAIN_PATH)
y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
raw = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")

x2 = build_features2(raw)
x1 = build_features(raw)
x2c, x1c = x2.copy(), x1.copy()

hours = df["hours_spent"].to_numpy(dtype=float)
for c in CAT_COLS:
    x2c[c] = x2c[c].astype("category")
    x1c[c] = x1c[c].astype("category")


def rmsle_t(p):
    return float(np.sqrt(np.mean((np.log1p(hours) - np.log1p(np.clip(np.expm1(p), 0, None))) ** 2)))

def teacher_oof(fold_seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
    folds = list(skf.split(np.zeros(len(df)), df["hours_bucket"].astype(str)))
    o = [np.zeros(len(df)) for _ in range(4)]

    for tr, va in folds:
        preds=[]
        for s in SEEDS8:
            m = CatBoostRegressor(iterations=1050, learning_rate=0.035, depth=8, l2_leaf_reg=8.0, loss_function="RMSE", verbose=False, allow_writing_files=False, thread_count=4, random_seed=s)
            m.fit(x2.iloc[tr], y_log[tr], cat_features=CAT_COLS, verbose=False)
            preds.append(m.predict(x2.iloc[va]))

        o[0][va] = np.mean(preds, axis=0)
        m = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.8, reg_lambda= 1.0, enable_categorical=True, tree_method="hist", random_state=42, n_jobs=4)
        m.fit(x2c.iloc[tr], y_log[tr]); o[1][va] = m.predict(x2c.iloc[va])
        m.fit(x1c.iloc[tr], y_log[tr]); o[2][va] = m.predict(x1c.iloc[va])

        m=CatBoostRegressor(iterations=1050, learning_rate=0.035, depth=8, l2_leaf_reg=8.0, grow_policy="Lossguide", max_leaves=128, loss_function="RMSE", verbose=False, allow_writing_files=False, thread_count=4, random_seed=42)
        m.fit(x2.iloc[tr], y_log[tr], cat_features=CAT_COLS, verbose=False)
        o[3][va] = m.predict(x2.iloc[va])
        print(f"fold done with seed {fold_seed}", flush=True)

    P=np.vstack(o).T
    w, _ =nnls(P, y_log)
    return P @ w, w

targets = []
for s in (22, 7, 99):
    t, w = teacher_oof(s)
    print(f"teacher oof seed {s}:", round (rmsle_t(t), 5), w.round(3), flush=True)
    targets.append(t)

bagged = np.mean(targets, axis=0)
print("bagged teacher:", round(rmsle_t(bagged), 5), flush=True)
np.save(ROOT / "teacher_oof_bagged.npy", bagged)
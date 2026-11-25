from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.data import CAT_COLS, LABEL_COLS, build_features

TRAIN_PATH = Path("training_data/train.csv")

SEEDS = [42, 123, 456, 789, 999]

PARAMS = dict(
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="RMSE",
    eval_metric="RMSE",
    early_stopping_rounds=50,
    verbose=0,
    allow_writing_files=False,
)

df = pd.read_csv(TRAIN_PATH)
y = np.log1p(df["hours_spent"])
buckets = df["hours_bucket"]
x = build_features(df.drop(columns=LABEL_COLS + ["project_id"]))

n_models = len(SEEDS) * 5
all_oof = np.zeros((len(y), n_models))
all_oof_mask = np.zeros((len(y), n_models), dtype=bool)
Path("models").mkdir(exist_ok=True)

model_idx = 0
for si, seed in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(x, buckets), 1):
        x_tr, y_tr = x.iloc[tr], y.iloc[tr]
        x_in, x_es, y_in, y_es = train_test_split(
            x_tr, y_tr, test_size=0.15, random_state=fold, stratify=buckets.iloc[tr]
        )
        p = dict(PARAMS)
        p["random_seed"] = 1000 * si + 100 + fold
        model = CatBoostRegressor(**p, cat_features=CAT_COLS)
        model.fit(x_in, y_in, eval_set=(x_es, y_es))
        model.save_model(Path("models") / f"catboost_s{si}_f{fold}.json")
        all_oof[va, model_idx] = model.predict(x.iloc[va])
        all_oof_mask[va, model_idx] = True
        cv_fold = root_mean_squared_error(y.iloc[va], all_oof[va, model_idx])
        print(f"model {model_idx} (seed {si} fold {fold}): {cv_fold:.4f}")
        model_idx += 1

# Uniform CV (masked average)
uniform_pred = np.zeros(len(y))
for i in range(n_models):
    mask = all_oof_mask[:, i]
    uniform_pred[mask] += all_oof[mask, i]
uniform_pred /= all_oof_mask.sum(axis=1)
cv = root_mean_squared_error(y, uniform_pred)
print(f"uniform CV: {cv:.4f}")

print(f"cv: {cv:.4f}")

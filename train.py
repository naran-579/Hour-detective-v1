from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.data import CAT_COLS, LABEL_COLS,  build_features

TRAIN_PATH = Path("training_data/train.csv")

SEEDS = [42, 123, 456, 789, 101112]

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
all_oof = np.zeros((len(y), len(SEEDS)))
Path("models").mkdir(exist_ok=True)

for si, SEED in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(skf.split(x,buckets), 1):
        x_tr, y_tr = x.iloc[tr], y.iloc[tr]
        x_in, x_es, y_in, y_es = train_test_split(
            x_tr, y_tr, test_size=0.15, random_state=fold, stratify=buckets.iloc[tr]
        )
        p=dict(PARAMS)
        p["random_seed"] = 1000 * si + 100 + fold
        model = CatBoostRegressor(**p, cat_features=CAT_COLS)
        model.fit(x_in, y_in, eval_set=(x_es, y_es))
        model.save_model(Path("models") / f"catboost_s{si}_f{fold}.json")
        all_oof[va, si] = model.predict(x.iloc[va])
        print(f" seed {SEED}, fold {fold}: {root_mean_squared_error(y.iloc[va], all_oof[va, si]):.4f}")
     

cv = root_mean_squared_error(y, all_oof.mean(axis=1))

model_cvs =[]
for si in range(len(SEEDS)):
    for fold in range(5):
        idx = si * 5 + fold
        cv_i = root_mean_squared_error(y, all_oof[:, idx])
        model_cvs.append(cv_i)
        print(f"model {idx} (seed {si} fold {fold + 1}) CV: {cv_i:.4f}")

weights = np.array([1 / (c**2) for c in model_cvs])
weights /= weights.sum()
print (f"weights: {weights.round(6)}")


hours_oof = np.expm1(all_oof)
weighted_hours = np.average(hours_oof, axis = 1, weights=weights)
cv_weighted = root_mean_squared_error(y, np.log1p(np.clip(weighted_hours, 0.1, 140.7)))
print(f"weighted hours CV: {cv_weighted:.4f} (uniform: {cv:.4f})")

np.save("models/ensemble_weights.npy", weights)




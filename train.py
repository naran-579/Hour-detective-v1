from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.data import CAT_COLS, LABEL_COLS,  build_features

TRAIN_PATH = Path("training_data/train.csv")

SEED = 42

PARAMS = dict(
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="RMSE",
    eval_metric="RMSE",
    early_stopping_rounds=50,
    random_seed=SEED,
    verbose=0,
    allow_writing_files=False,
)

df = pd.read_csv(TRAIN_PATH)
y = np.log1p(df["hours_spent"])
buckets = df["hours_bucket"]
x = build_features(df.drop(columns=LABEL_COLS + ["project_id"]))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(y))
Path("models").mkdir(exist_ok=True)

for fold, (tr, va) in enumerate(skf.split(x, buckets), start = 1):
    x_tr, y_tr = x.iloc[tr], y.iloc[tr]
    x_in, x_es, y_in, y_es = train_test_split(
        x_tr, y_tr, test_size=0.15, random_state=fold, stratify=buckets.iloc[tr]
    )

    p=dict(PARAMS)
    p["random_seed"] = 100 + fold
    model = CatBoostRegressor(**p, cat_features=CAT_COLS)
    model.fit(x_in, y_in, eval_set=(x_es, y_es))
    model.save_model(Path("models") / f"catboost_fold{fold}.json")
    oof[va] = model.predict(x.iloc[va])
    print (f"fold {fold} {root_mean_squared_error(y.iloc[va], oof[va]):.4f}")


assert oof.std() > 0.1, "oof not filled"
print (f"cv: {root_mean_squared_error(y, oof):.4f}")

from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split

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




def build_features(x):
    x = x.copy()
    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")

    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown") .astype("category")
    return x

df = pd.read_csv(TRAIN_PATH)
y = np.log1p(df["hours_spent"])
buckets = df["hours_bucket"]
x = build_features(df.drop(columns=LABEL_COLS + ["project_id"]))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(y))
Path("models").mkdir(exist_ok=True)

for fold, (tr,va) in enumerate(skf.split(x,buckets), start = 1):

    oof[va] = model.predict(x.iloc[va])
    print(f"fold {fold}: {root_mean_squared_error(y.iloc[va], oof[va]):.4f}")

assert oof.std() > 0.1, "oof not filled" 
print(f"cv: {root_mean_squared_error(y, oof):.4f}")
from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

TRAIN_PATH = Path("training_data/train.csv")
LABEL_COLS = ["hours_spent", "hours_bucket", "log_hours"]
BOOL_COLS = [
    "has_custom_art",
    "is_mobile_responsive",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
]

CAT_COLS = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
    "author_prior_projects",
    "author_account_age_years",

]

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

model.fit(x.iloc[tr], y.iloc[tr])


def build_features(x):
    x = x.copy()
    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")
        x[col] = x[col].map({True: 1.0, False: 0.0})

    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown") .astype("category")
    return x

df = pd.read_csv(TRAIN_PATH)
y = np.log1p(df["hours_spent"])
buckets = df["hours_bucket"]
x = build_features(df.drop(columns=LABEL_COLS + ["project_id"]))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(y))

for fold, (tr,va) in enumerate(skf.split(x,buckets), start = 1):
    model = CatBoostRegressor(**PARAMS, cat_features=CAT_COLS)
    model.fit(x.iloc[tr], y.iloc[tr], eval_set=(x.iloc[va], y.iloc[va]))
    oof[va] = model.predict(x.iloc[va])
    print(f"fold {fold}: {root_mean_squared_error(y.iloc[va], oof[va]):.4f}")

print(f"cv: {root_mean_squared_error(y, oof):.4f}")
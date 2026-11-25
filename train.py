from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import stratifiedKFold

TRAIN_PATH = Path("training_data/train.csv")
LABEL_COLS = ["hours_spent", "hours_bucket", "log_hours"]
BOOL_COLS = [
    "has_custom_art"
    "is_mobile_responsive"
    "is_multiplayer"
    "mentions_ai_api"
    "is_clone_or_tutorial"
]

Cat_COLS = [
    "commit_cadence"
    "primary_language"
    "framework"
    "hosting_type"
    "project_category"
    "author_prior_projects"
    "author_account_age_years"

]

SEED = 42
PARAMS = dict(
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    12_leaf_reg=3.0,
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
        x[col] = x[col].map({"True": 1.0, "False":0.0})

    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown") .astype("category")
    
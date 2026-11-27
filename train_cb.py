from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.data import build_features, CAT_COLS, LABEL_COLS

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "training_data" / "train.csv"
MODEL_DIR = ROOT / "models_final"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(TRAIN_PATH)
y = np.log1p(df["hours_spent"].to_numpy(dtype=float))
rng = np.random.default_rng(0)
y = y + rng.normal(0, 0.20, len(y))
x1 = build_features(df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore"))

for seed in (42, 123, 456, 789):
    m = CatBoostRegressor(
        iterations=1050, learning_rate=0.035, depth=8, l2_leaf_reg=8.0,
        loss_function="RMSE", random_seed=seed, verbose=False,
        allow_writing_files=False, thread_count=4,
    )
    m.fit(x1, y, cat_features=CAT_COLS, verbose=False)
    m.save_model(str(MODEL_DIR / f"student_cb_{seed}.cbm"))
    print(f"Saved cb seed {seed}", flush=True)


import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from src.data import LABEL_COLS, CAT_COLS, build_features
from src.features2 import build_features2
from src.features5 import build_features5

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"
W_CB, W_D = 0.7, 0.3
MIN_HOURS, MAX_HOURS = 0.1, 140.7
CB_NOISE_SDS = (0.10, 0.20, 0.30)
CB_SEEDS = (42, 123)
def build_xy(df):
    y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
    raw = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")
    
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from src.data import LABEL_COLS
from src.features2 import build_features2
from src.features5 import build_features5

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
W_CB, W_D = 0.45, 0.55
MIN_HOURS, MAX_HOURS = 0.1, 140.7

def main():
    test = pd.read_csv(ROOT / "test.csv")
    ids = test["project_id"] if "project_id" in test.columns else pd.Series(range(len(test)), name="project_id")
    x = test.drop(columns=["project_id"] + LABEL_COLS, errors="ignore")
    x2 = build_features2(x)
    for c in x2.columns:
        if str(x2[c].dtype) == "category":
            x2[c] = x2[c].astype("category")
    x5 = build_features5(x)
    for c in x5.columns:
        if str(x5[c].dtype) == "category":
            x5[c] = x5[c].astype("category")

    cbs, xs, ls = [], [], []
    for path in sorted(MODEL_DIR.glob("cb6_*.cbm")):
        m = CatBoostRegressor(); m.load_model(str(path)); cbs.append(m)
    for path in sorted(MODEL_DIR.glob("v5xgb_*.json")):
        m = xgb.XGBRegressor(); m.load_model(str(path)); xs.append(m)
    for path in sorted(MODEL_DIR.glob("v5lgb_*.txt")):
        ls.append(lgb.Booster(model_file=str(path)))

    cb_pred = np.mean([m.predict(x2) for m in cbs], axis=0)
    d_pred = 0.5 * np.mean([m.predict(x5) for m in xs], axis=0) + 0.5 * np.mean([m.predict(x5) for m in ls], axis=0)
    log_pred = W_CB * cb_pred + W_D * d_pred
    preds = np.clip(np.expm1(log_pred), MIN_HOURS, MAX_HOURS)
    pd.DataFrame({"project_id": ids, "hours_spent": preds}).to_csv(ROOT / "predictions.csv", index=False)
    print(f"wrote predictions.csv with {len(preds)} rows; range {preds.min():.2f}..{preds.max():.2f}, mean {preds.mean():.2f}")

if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from src.features2 import build_features2
from src.data import LABEL_COLS, build_features, CAT_COLS

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models_final"
MIN_HOURS, MAX_HOURS = 0.1, 140.7

def load_students():
    xgb_models, lgb_models, cb_models = [], [], []
    for path in sorted(MODEL_DIR.glob("student_xgb_*.json")):
        m = xgb.XGBRegressor()
        m.load_model(str(path))
        xgb_models.append(m)
    for path in sorted(MODEL_DIR.glob("student_lgb_*.txt")):
        lgb_models.append(lgb.Booster(model_file = str(path)))
    for path in sorted(MODEL_DIR.glob("student_cb_*.cbm")):
        m = CatBoostRegressor()
        m.load_model(str(path))
        cb_models.append(m)
    if not xgb_models and not lgb_models and not cb_models:
        raise FileNotFoundError(f"No student models in {MODEL_DIR}. are you sure you trained them?")
    return xgb_models, lgb_models, cb_models


def main():
    test_path = ROOT / "test.csv"
    test = pd.read_csv(test_path)

    ids = test["project_id"] if "project_id" in test.columns else pd.Series(range(len(test)), name = "project_id")
    x = test.drop(columns=["project_id"] + LABEL_COLS, errors="ignore")
    x2 = build_features2(x)
    x2c = x2.copy()
    for c in x2c.columns:
        if str(x2c[c].dtype) == "category":
            x2c[c] = x2c[c].astype("category")

    xgb_models, lgb_models, cb_models = load_students()
    xgb_log = np.mean([m.predict(x2c) for m in xgb_models], axis = 0) if xgb_models else None
    lgb_log = np.mean([m.predict(x2c) for m in lgb_models], axis = 0) if lgb_models else None
    soup_parts = [p for p in (xgb_log, lgb_log) if p is not None]
    log_pred = np.mean(soup_parts, axis = 0)

    if cb_models:
        x1 = build_features(x)
        cb_log = np.mean([m.predict(x1) for m in cb_models], axis = 0)
        log_pred = 0.5 * log_pred + 0.5 * cb_log


    preds = np.clip(np.expm1(log_pred), MIN_HOURS, MAX_HOURS)
    out = pd.DataFrame({"project_id": ids, "hours_spent": preds})
    out.to_csv(ROOT / "predictions.csv", index = False)

    print(f"wrote predictions.csv with {len(out)} rows; "f"hours range {preds.min():.2f}..{preds.max():.2f}, mean {preds.mean():.2f}")


if __name__ == "__main__":
    main()

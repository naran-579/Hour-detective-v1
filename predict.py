from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from src.data import LABEL_COLS, build_features

MODEL_DIR = Path("models")
MIN_HOURS, MAX_HOURS = 0.1, 140.7

def load_models(model_dir=MODEL_DIR):
    paths=sorted(Path(model_dir).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No models found in {model_dir}")
    return [CatBoostRegressor().load_model(str(p)) for p in paths]


def predict_hours(models, x):

    weights = np.array[0.1998 0.2001 0.1998 0.2001 0.2002]
    preds = np.average([np.exmp1(m.predict(x)) for m in models], axis = 0, weights=weights)
    return np.clip(preds, MIN_HOURS, MAX_HOURS)

def main():
    df = pd.read_csv("test.csv")
    if "project_id" in df.columns:
        ids = df["project_id"]
        df =df.drop(columns="project_id")
    else:
        ids = pd.Series(range(len(df)), name="project_id")

    df = df.drop(columns=[c for c in LABEL_COLS if c in df.columns])
    preds = predict_hours(load_models(), build_features(df))
    out = pd.DataFrame({"project_id": ids, "hours_spent": preds})
    out.to_csv("predictions.csv", index=False)
    print(f"wrote predictions.csv with {len(out)} rows")


if __name__ == "__main__":
    main()
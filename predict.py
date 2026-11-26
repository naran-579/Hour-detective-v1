import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import LABEL_COLS, build_features

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MIN_HOURS, MAX_HOURS = 0.1, 140.7
THREAD_COUNT = 1


def load_models():
    paths = sorted(MODEL_DIR.glob("optimized_catboost_*.json"))
    if not paths:
        paths = sorted(MODEL_DIR.glob("distilled_catboost_*.json"))
    if not paths:
        raise FileNotFoundError(
            f"No CatBoost prediction models found in {MODEL_DIR}. "
            "Run train_optimized.py or distill.py first."
        )
    models = []
    for path in paths:
        model = CatBoostRegressor()
        model.load_model(str(path), format="json")
        models.append(model)
    return models


def load_bucket_model():
    # The optimized CatBoost-only ensemble has no bucket correction.
    if list(MODEL_DIR.glob("optimized_catboost_*.json")):
        return None, 0.0, None, None
    info_path = MODEL_DIR / "distill_info.json"
    model_path = MODEL_DIR / "distilled_bucket_classifier.json"
    if not info_path.exists() or not model_path.exists():
        return None, 0.0, None, None
    info = json.loads(info_path.read_text())
    model = CatBoostClassifier()
    model.load_model(str(model_path), format="json")
    return (
        model,
        float(info.get("bucket_blend_weight", 0.0)),
        info.get("hour_buckets"),
        info.get("bucket_log_means"),
    )


def predict_hours(models, x, bucket_model=None, bucket_blend=0.0,
                  hour_buckets=None, bucket_log_means=None):
    # The student models predict log1p(hours), so average on that scale.
    log_predictions = np.mean(
        [model.predict(x, thread_count=THREAD_COUNT) for model in models],
        axis=0,
    )
    if bucket_model is not None and bucket_blend > 0:
        class_probabilities = bucket_model.predict_proba(x, thread_count=THREAD_COUNT)
        aligned = np.zeros((len(x), len(hour_buckets)), dtype=float)
        for source_index, label in enumerate(bucket_model.classes_):
            aligned[:, hour_buckets.index(str(label))] = class_probabilities[:, source_index]
        bucket_prediction = aligned @ np.asarray(bucket_log_means, dtype=float)
        log_predictions = (
            (1.0 - bucket_blend) * log_predictions
            + bucket_blend * bucket_prediction
        )
    predictions = np.expm1(log_predictions)
    return np.clip(predictions, MIN_HOURS, MAX_HOURS)


def main():
    test_path = ROOT / "test.csv"
    test = pd.read_csv(test_path)

    if "project_id" in test.columns:
        ids = test["project_id"]
    else:
        ids = pd.Series(range(len(test)), name="project_id")

    x = test.drop(columns=["project_id"] + LABEL_COLS, errors="ignore")
    x = build_features(x)
    bucket_model, bucket_blend, hour_buckets, bucket_log_means = load_bucket_model()
    predictions = predict_hours(
        load_models(), x, bucket_model, bucket_blend, hour_buckets, bucket_log_means
    )

    output = pd.DataFrame({"project_id": ids, "hours_spent": predictions})
    output.to_csv(ROOT / "predictions.csv", index=False)
    print(f"wrote predictions.csv with {len(output)} rows")


if __name__ == "__main__":
    main()

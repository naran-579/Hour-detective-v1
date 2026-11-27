"""Regenerates tabpfn_oof_x1.npy: out-of-fold TabPFN-v2 (2.2.1) predictions on the
v1 feature set, 5-fold StratifiedKFold seed 22. Requires tabpfn + torch
(training-requirements.txt). Run before train_students.py if the .npy is missing.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
from sklearn.model_selection import StratifiedKFold

from src.data import LABEL_COLS, CAT_COLS, build_features

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "training_data" / "train.csv")
y_log = np.log1p(df["hours_spent"].to_numpy(dtype=float))
raw = df.drop(columns=LABEL_COLS + ["project_id"], errors="ignore")
x1 = build_features(raw)
x1n = x1.copy()
for c in CAT_COLS:
    x1n[c] = x1n[c].astype("category").cat.codes.astype(float).replace(-1.0, np.nan)

from tabpfn import TabPFNRegressor

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=22)
folds = list(skf.split(np.zeros(len(df)), df["hours_bucket"].astype(str)))

oof = np.zeros(len(df))
for i, (tr, va) in enumerate(folds):
    t0 = time.time()
    m = TabPFNRegressor()
    m.fit(x1n.iloc[tr], y_log[tr])
    oof[va] = m.predict(x1n.iloc[va])
    print(f"fold {i} done in {time.time()-t0:.1f}s", flush=True)

np.save(ROOT / "tabpfn_oof_x1.npy", oof)
print("saved tabpfn_oof_x1.npy")

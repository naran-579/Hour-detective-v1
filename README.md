# Hour detective v1

A small AI model made for Hack Club haggle week 1 that predicts how many of the hours logged on a project will be approved by a reviewer solely based on the project metadata.

## Approach

The shipped model is a **pure TabPFN-distilled ensemble**: gradient-boosted trees that were trained to imitate a pretrained tabular foundation model instead of the raw labels.

Training happens in two steps:

1. **Teacher (train_tabpfn.py)** — TabPFN-v2 (`tabpfn==2.2.1`, built with PriorLabs-TabPFN) runs over the v1 feature set in 5-fold cross-validation (seed 22), producing out-of-fold predictions for every training row (`tabpfn_oof_x1.npy`). Requires torch + tabpfn (`training-requirements.txt`).

2. **Student (train_students.py)** — 2x XGBoost (depth-6, 2500 iters) + 2x LightGBM (31 leaves), seeds 42/123, trained on the FULL training set with the teacher's out-of-fold predictions as the target. The raw labels are never used directly.

At prediction time `predict.py` averages the XGBoost seed-mean and LightGBM seed-mean 50/50. The teacher does not run at predict time — only the 4 small gradient-boosted models (~44 MB total), so 500 rows predict in about 2 seconds on 2 vCPUs.

## Why the student never sees the raw labels

Two honest evaluations drove this choice:

- **Random holdouts** (450-row splits from train.csv): the mixed target (half teacher + half true labels) scores best here (~0.634 RMSLE).
- **Leave-one-category-out exam** (train without entire project categories — game/app/website/tool — then predict them): the pure-teacher student wins (~0.662), while both the direct model (~0.719) and the mixed target (~0.681) fall behind, because true-label correction teaches classroom-specific patterns that do not transfer to projects unlike anything in the training set.

Since the leaderboard is 500 projects this model has never seen, the out-of-group exam is the one worth optimizing, so the pure-teacher student ships.

## Results

- pure-teacher (shipped): ~0.647 on random holdouts, **~0.662 leave-one-category-out (best tested)**
- mixed target: ~0.634 random holdouts, ~0.681 leave-one-category-out
- direct (no distillation): ~0.649 random holdouts, ~0.719 leave-one-category-out

(All cross-validation scores on the training set, NOT leaderboard scores.)

## Training data

Found at https://haggle.hackclub.com/competitions/hour-detective/data/

No other data was used to train this model per the rules. The only pretrained component is the tabpfn 2.2.1 Python library, used strictly as a teacher on train.csv.

## Train

1. `python -m pip install -r requirements.txt` and `python -m pip install -r training-requirements.txt`
2. `python train_tabpfn.py` (skippable if `tabpfn_oof_x1.npy` already exists)
3. `python train_students.py`

## Predict

Put the projects to predict in `test.csv` and run `predict.py`.

## License

Built with PriorLabs-TabPFN (`tabpfn==2.2.1`, Prior Labs License v1.1 — see `THIRD_PARTY_LICENSES.md`).

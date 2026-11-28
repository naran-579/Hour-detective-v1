# Hour detective v1

A small AI model made for Hack Club haggle week 1 that predicts how many of the hours logged on a project will be approved by a reviewer solely based on the project metadata.

## Approach

The shipped model is an all-direct blend (no teacher/distillation content) with
out-of-fold noise filtering. "Noisy" training rows (worst 5–8% by 3-fold OOF
|residual| from a quick XGBoost) are hard-removed before fitting:

- 6× CatBoost (1200 it / lr 0.05 / depth 6 / l2 8, v2 features, direct log1p
  targets with noise 0.1/0.2/0.3 × seeds 42/123) on the 95% cleanest rows
- 2× XGBoost + 2× LightGBM (2500 it / lr 0.03, extended v5 features,
  y + noise 0.2) on the 92% cleanest rows

At prediction time predict.py blends in log space:
0.45 * mean(CatBoost) + 0.55 * (0.5 * mean(XGB) + 0.5 * mean(LGB)),
then clips to [0.1, 140.7]. Only the 10 tree models are loaded (~51 MB total),
so 500 rows *should* predict in about 2 seconds on 2 vCPU with no internet.

## Results

-  ~0.636 RMSLE pooled across two honest 450-row holdouts (900 rows total)
-  0.6609 RMSLE honest 2-fold out-of-fold CV on all 4500 rows for the previous
  ship; run `python train_models.py --cv` to reproduce the number for the
  current recipe (lower-data folds, so expected to be worse than the holdout
  number)

## Train

1. python -m pip install -r requirements.txt
2. Put train.csv in training_data/
3. python train_models.py (regenerates everything in models/, so optional)


## Predict

Put the projects to predict in test.csv and run predict.py.
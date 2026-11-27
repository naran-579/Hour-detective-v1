# Hour detective v1

A small AI model made for Hack Club haggle week 1 that predicts how many of the hours logged on a project will be approved by a reviewer solely based on the project metadata.

## Approach

The shipped model is a direct blend (x4 catboost, x2 lightgbm and x2 xgboost)

At prediction time predict.py blends in log space:
0.7 * mean(CatBoost seeds) + 0.3 * (0.5 * mean(XGB) + 0.5 * mean(LGB)),
then clips to [0.1, 140.7]. Only the 8 tree models are loaded (~61 MB total),
so 500 rows predict in about 2 seconds on 2 vCPU with no internet.

## Results

-  ~0.6305 RMSLE pooled across two honest 450-row holdouts (900 rows total)
-  0.6609 RMSLE honest 2-fold out-of-fold CV on all 4500 rows (`python train_models.py --cv`; lower-data folds, so expected to be worse than the holdout number)

## Train

1. python -m pip install -r requirements.txt
2. Put train.csv in training_data/
3. python train_models.py (regenerates everything in models/)
**NOTE: The committed models/ were produced by exactly this script, so retraining
is optional.**

## Predict

Put the projects to predict in test.csv and run predict.py.
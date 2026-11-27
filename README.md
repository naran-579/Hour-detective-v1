# Hour detective v1

A small AI model made for Hack Club haggle week 1 that predicts how many of the hours logged on a project will be approved by a reviewer solely based on the project metadata

## Approach: teacher–student distillation + prediction soup + direct blend
Training happens in three steps:

- train_teacher.py — trains a diverse teacher ensemble (CatBoost with 8 seeds, two XGBoost variants, and a CatBoost Lossguide) with 5-fold CV, then blends their out-of-fold predictions with a non-negative least squares fit. This is repeated for 3 different fold seeds (22/7/99) and averaged ("bagging"), producing teacher_oof_bagged.npy.

- train_students.py — trains shallow, fast students (XGBoost depth-5 + LightGBM 15-leaves, 2500 iters at lr 0.08) on the FULL training set with the bagged teacher OOF predictions as the target. The students learn a denoised version of the labels, which generalizes better than fitting the raw hours directly.

- train_cb.py — trains a direct 4-seed CatBoost ensemble on the raw labels with the v1 feature set (no distillation).

The final submission is a "soup" of models: 16 students = 4 target variants (clean teacher target + the same target with Gaussian noise at sigma 0.10 / 0.20 / 0.30) x 2 seeds x 2 model families. Each variant learns a slightly different version of the signal; averaging their predictions cancels their individual mistakes. At prediction time the 16-student soup is averaged 50/50 with the direct CatBoost ensemble (predict.py). No teacher models are needed for prediction.
## Results (5-fold out-of-fold RMSLE)
v1 single CatBoost baseline: 0.6564
distilled student ensemble: ~0.61
(These are cross-validation scores on the training set, NOT leaderboard scores.)



## Training data

Found at https://haggle.hackclub.com/competitions/hour-detective/data/

No other data was used to train this model per the rules

## Train

Training is a three-step distillation pipeline:

1. Install everything from requirements with python -m pip install -r requirements.txt (note: beware of segfaults due to architecture mismatches)
2. python train_teacher.py
3. python train_students.py
4. python train_cb.py


## Predict
put the projects to predict in test.csv and run predict.py



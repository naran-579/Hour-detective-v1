# Hour detective v1

A small AI model made for Hack CLub haggle week 1 that predicts how many of the hours logged on a project will be apporved by a reviewer solely based on the project metadata

## Approach: teacher–student distillation
Training happens in two steps:

train_teacher.py - trains a diverse teacher ensemble (CatBoost with 8 seeds, two XGBoost variants, and a CatBoost Lossguide) with 5-fold CV, then blends their out-of-fold predictions with a non-negative least squares fit. This is repeated for 3 different fold seeds (22/7/99) and averaged ("bagging"), producing teacher_oof_bagged.npy.
train_students.py — trains shallow, fast students (2x XGBoost + 2x LightGBM, depth-4 capacity) on the FULL training set with the bagged teacher OOF predictions as the target. The students learn a denoised version of the labels, which generalizes better than fitting the raw hours directly.
At prediction time the 2 XGBoost and 2 LightGBM students are averaged 50/50
(predict.py). No teacher models are needed for inference.

## Results (5-fold out-of-fold RMSLE)
v1 single CatBoost baseline: 0.6564
distilled student ensemble: ~0.616
(These are cross-validation scores on the training set, NOT leaderboard scores.)



## Training data

Found at https://haggle.hackclub.com/competitions/hour-detective/data/

No other data was used to train this model per the rules

## Train

Training is currently a two-step distillation pipeline

1. Install everything from requirements with python -m pip install -r requirements.txt

Note:beware of segfaults due to architecture mismatches
2. python train_teacher.py
2. python train_students.py

##Predict
put the projects to predict in test.csv and run predict.py



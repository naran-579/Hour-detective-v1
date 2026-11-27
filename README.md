# Hour detective v1

A small AI model made for Hack Club haggle week 1 that predicts how many of the hours logged on a project will be approved by a reviewer solely based on the project metadata

## Approach: TabPFN distillation (teacher-student)

Training happens in two steps:

- train_tabpfn.py — runs TabPFN-v2 (tabpfn==2.2.1, built with PriorLabs-TabPFN) over the v1 feature set in 5-fold cross-validation (seed 22) and saves its out-of-fold predictions as tabpfn_oof_x1.npy. TabPFN is a pretrained tabular foundation model; its OOF predictions act as a teacher signal. Requires torch + tabpfn (training-requirements.txt).

- train_students.py — trains 2x XGBoost (depth-4) + 2x LightGBM (31 leaves), 1500 iters, on the FULL training set with the mixed target 0.5 * (log1p(hours) + gaussian noise sigma 0.20) + 0.5 * TabPFN-OOF. The teacher signal regularizes the students beyond what the 4500 labels alone can express; label noise guards against overfitting the raw labels.

At prediction time predict.py averages the XGBoost seed-mean and LightGBM seed-mean 50/50. No teacher model runs at predict time — only the 4 small gradient-boosted models (~15 MB total).

## Results

v1 single CatBoost baseline: 0.6564 (5-fold OOF RMSLE)
direct trio ensemble: ~0.648 (mean over two disjoint 450-row holdouts, seeds 555/777)
TabPFN-distilled ensemble: ~0.636 (same holdouts; a 0.6152 / b 0.6578)
(These are cross-validation scores on the training set, NOT leaderboard scores.)

## Training data

Found at https://haggle.hackclub.com/competitions/hour-detective/data/

No other data was used to train this model per the rules. The only pretrained component is the tabpfn 2.2.1 Python library, used strictly as a teacher on train.csv.

## Train

Training is a two-step pipeline:

1. Install everything from requirements with python -m pip install -r requirements.txt and python -m pip install -r training-requirements.txt (note: beware of segfaults due to architecture mismatches)
2. python train_tabpfn.py (skippable if tabpfn_oof_x1.npy already exists)
3. python train_students.py

## Predict

put the projects to predict in test.csv and run predict.py

## License

Built with PriorLabs-TabPFN (tabpfn==2.2.1, Prior Labs License v1.1 — see THIRD_PARTY_LICENSES.md).

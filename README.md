# Hour detective v1

A small AI model made for Hack CLub haggle week 1 that predicts how many of the hours logged on a project will be apporved by a reviewer solely based on the project metadata

## Training data

Found at https://haggle.hackclub.com/competitions/hour-detective/data/

No other data was used to train this model per the rules

## Train and predict

The current training path uses a CatBoost ensemble and does not load TabPFN (future versions may do this, I am currently awaiting license clarification).
Install the singular dependency, then train the models:

```bash
python -m pip install -r training-requirements.txt
python train_optimized.py
```

`python distill.py` remains as an alias for the same CatBoost-only trainer.
To produce `predictions.csv`, put `test.csv` next to this README and run:

```bash
python predict.py
```

The four-seed CatBoost setup measured 0.6569 five-fold OOF RMSLE on the
provided training set. This is NOT a
leaderboard score, and there may be some variation. The best blended OOF number observed during experimentation
was 0.6567 and was selected on those same folds, so it is a tuning score.


## files necessary for **PREDICTION** (not training)

predict.py
src/
models/optimized_catboost_0.json
models/optimized_catboost_1.json
models/optimized_catboost_2.json
models/optimized_catboost_3.json
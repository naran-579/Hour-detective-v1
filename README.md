# Hour detective v1

## Train and predict

The current training path uses a CatBoost ensemble and does not load TabPFN.
Install the training dependency, then train the models:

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
provided training set. This is a local cross-validation estimate, not a
leaderboard score. The best blended OOF number observed during experimentation
was 0.6567 and was selected on those same folds, so it is a tuning score.


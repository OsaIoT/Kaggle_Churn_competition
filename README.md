# Kaggle Churn Prediction 26-27

## Workflow

```
data/*.parquet ──► utils.py, trend_features.py ──► X, y ──► notebook: model ──► utils.py ──────────► results.md
                  (labels, features,                                            (cross_validate,
                   page shares)                                                  compare_cv)
                                                            05_final ──► evaluation.py ──► submissions/ ──► Kaggle
                                                                         (make_submission)
```

Validation is in time, like the real task: features use only the events before a cutoff, the label is a cancellation in the 10 days after it. At every cutoff we keep the users seen before it, not cancelled before it and with at least one event in the label period: the test users seem to be chosen this way (see the Kaggle check in `01_baseline`).

The first notebooks train on one cutoff (31 Oct) with `make_features`, counts in the last 30 days. From the second part of `02_logistic` on, training stacks 5 snapshots of the users at cutoffs 4 days apart, to have more churners to learn from, and `make_rate_features` turns the whole history before each cutoff into rates per day, so that snapshots with 2 weeks of history and the test with 50 days can share one model.

| Set | Cutoffs (`utils.py`) | Label |
|---|---|---|
| train | 15, 19, 23, 27, 31 Oct (`TRAIN_CUTOFFS`) | cancels in the 10 days after each cutoff, by 10 Nov |
| validation | 10 Nov (`VAL_CUTOFF`) | cancels 10 – 20 Nov |
| final model | 17, 21, 25, 29 Oct, 2, 6, 10 Nov (`FINAL_CUTOFFS`) | cancels in the 10 days after each cutoff, by 20 Nov |
| test | 20 Nov (`TEST_CUTOFF`) | hidden (after 20 Nov) |

One validation cutoff has about 670 churners, so its balanced accuracy moves by about 0.01 by chance. To compare models and features we also cross-validate with `cv_folds`:
- three validation cutoffs (2, 6 and 10 Nov, `CV_CUTOFFS`), each trained on the snapshots whose label period ends by it;
- the users are split into 5 groups, so a model is never scored on users it was trained on, like the test users, who are never in train.

The final model is trained like a fold that validates at 20 Nov, on every snapshot whose label period ends by then.

The Kaggle leaderboard shows only part of the test, and the final evaluation uses data that are not on Kaggle: models are chosen by cross-validation, not by the leaderboard.

Every experiment notebook follows the same steps: build the data with `utils.py` (and `trend_features.py` for the page shares), score each model with `cross_validate`, compare two models with `compare_cv` (a paired bootstrap over the users), add a row to `results.md`. AUC is the main criterion, the balanced accuracy at 0.5 the score of the task. Only `05_final` predicts the test and submits. Shared code is never copied into a notebook.

## Files

| File | What it does |
|---|---|
| `utils.py` | Constants (cutoffs, snapshots, horizon, seed), data loading, labels, features (counts and rates per day), stacked datasets, cross-validation folds and scores |
| `trend_features.py` | Page shares (raw and shrunk toward the average share), their prior, recent-window rates, the final feature lists `ACTIVITY_COLS` and `SHARE_COLS` |
| `evaluation.py` | Balanced accuracy, threshold choice, `validate`, `make_submission` |
| `00_eda.ipynb` | Data exploration, and which pages lead to a cancellation |
| `01_baseline.ipynb` | Always-0 and hand-written rule: the scores to beat, first submission |
| `02_logistic.ipynb` | Logistic regression: counts, rates per day, then cross-validation |
| `03_trees.ipynb` | Gradient boosting and forests; why validation keeps the users apart |
| `04_trend.ipynb` | Recent activity (no gain) and page shares: the 24 final features |
| `test_utils.ipynb`, `test_evaluation.ipynb` | Checks that the shared code works (labels, no leakage, submission format) |
| `results.md` | Score of every experiment, on validation and on Kaggle |
| `requirements.txt` | Python packages |

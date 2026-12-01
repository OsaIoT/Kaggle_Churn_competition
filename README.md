# Kaggle Churn Prediction 26-27

## Workflow

```
data/*.parquet ──► utils.py ──► X, y ──► notebook: model ──► evaluation.py ──► results.md
                  (labels,                                 (validate,          submissions/ ──► Kaggle
                   features)                                make_submission)
```

Validation is in time, like the real task: features use only the events before a cutoff, the label is a cancellation in the 10 days after it.

| Set | Features from | Label |
|---|---|---|
| train | events before 31 Oct | cancels 31 Oct – 10 Nov |
| validation | events before 10 Nov | cancels 10 – 20 Nov |
| test | events before 20 Nov | hidden (after 20 Nov) |

Every experiment notebook follows the same steps: build the data with `utils.py`, train a model, score it with `validate`, submit with `make_submission`, add a row to `results.md`. Shared code is never copied into a notebook.

## Files

| File | What it does |
|---|---|
| `utils.py` | Constants (cutoffs, horizon, seed), data loading, labels, base features |
| `evaluation.py` | Balanced accuracy, threshold choice, `validate`, `make_submission` |
| `00_eda.ipynb` | Data exploration |
| `01_baseline.ipynb` | Always-0 and hand-written rule: the scores to beat, first submission |
| `02_logistic.ipynb` | Logistic regression |
| `test_utils.ipynb`, `test_evaluation.ipynb` | Checks that the shared code works (labels, no leakage, submission format) |
| `results.md` | Score of every experiment, on validation and on Kaggle |
| `requirements.txt` | Python packages |

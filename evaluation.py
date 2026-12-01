import os
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.base import clone

# file with the ids that Kaggle expects in every submission
EXAMPLE_SUBMISSION = "data/example_submission.csv"

def evaluate(y_true, y_pred):
    """
    Evaluate the performance of a model using balanced accuracy score.

    Parameters:
    y_true (array-like): True labels.
    y_pred (array-like): Predicted labels.

    Returns:
    float: Balanced accuracy score.
    """
    return balanced_accuracy_score(y_true, y_pred)


def best_threshold(y_true, proba):
    """
    Find the probability threshold that maximizes balanced accuracy.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (0 = no churn, 1 = churn).
    proba : array-like of shape (n_samples,)
        Predicted probability of churn (class 1).

    Returns
    -------
    best_t : float
        Threshold with the highest balanced accuracy.
    best_score : float
        Balanced accuracy obtained with best_t.
    """
    # make it work even with lists
    proba = np.asarray(proba)

    # candidate thresholds, rounded so they print as 0.21 and not 0.21000000000000002
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    # initialize best threshold and best score 
    best_t = 0.5
    best_score = 0

    # loop over thresholds
    for t in thresholds:
        # convert probabilities into 0/1 labels using thresholds
        y_pred = (proba >= t).astype(int)
        # compute the score with the evaluate function
        score = evaluate(y_true, y_pred)
        # if it is the best so far, update 
        if score > best_score:
            best_t = t
            best_score = score 

    return best_t, best_score


def validate(model, X_train, y_train, X_val, y_val):
    """
    Train a model and evaluate it on the validation set.

    The model is cloned, fitted on the training set, and its churn
    probabilities on the validation set are used to choose the
    threshold that maximizes balanced accuracy.

    Parameters
    ----------
    model : sklearn estimator
        Unfitted classifier with a predict_proba method.
    X_train : pandas.DataFrame of shape (n_train, n_features)
        Training features, one row per user.
    y_train : pandas.Series of shape (n_train,)
        Training labels (0 = no churn, 1 = churn).
    X_val : pandas.DataFrame of shape (n_val, n_features)
        Validation features, one row per user.
    y_val : pandas.Series of shape (n_val,)
        Validation labels (0 = no churn, 1 = churn).

    Returns
    -------
    score : float
        Balanced accuracy on the validation set with the best threshold.
    t : float
        Best probability threshold.
    model : sklearn estimator
        Fitted copy of the model.
    """
    # copy of the model so the original is not modified
    model = clone(model)
    
    # train on the training set
    model.fit(X_train, y_train)

    # probability of churn (class 1) on the validation set
    proba = model.predict_proba(X_val)[:, 1]

    # choose the best threshold on the validation set
    t, score = best_threshold(y_val, proba)

    return score, t, model


def make_submission(ids, preds, path):
    """
    Takes the ids and the predictions and creates a .csv file.

    It performs some sanity checks before saving, excluding the 
    pandas default index.

    Parameters
    ----------
    ids : array-like of shape (n_users, )
        User ids of the test set (strings or integers). They must be
        exactly the ids of example_submission.csv.
    preds : array-like of shape(n_users, )
        Contains the prediction, either 0 or 1 (booleans are written as 0/1)
    path : str
        Tells where the file will be saved 

    Returns
    -------
    submission : pandas.DataFrame
        Table with two columns, id and target, also saved to path. 
    """

    # make it work even with lists
    ids = np.asarray(ids)
    preds = np.asarray(preds)

    # sanity checks before savings
    assert len(ids) == len(preds), "ids and preds have different lengths"
    assert set(preds) <= {0, 1}, "preds must contain only 0 and 1"
    assert len(set(ids)) == len(ids), "duplicated ids"

    # same users as the example submission: compare as strings, because
    # userId is a string in the parquet files and an integer in the csv
    example_ids = pd.read_csv(EXAMPLE_SUBMISSION)["id"].astype(str)
    assert set(ids.astype(str)) == set(example_ids), "ids differ from example_submission.csv"

    # build the submission table with the exact column names;
    # astype(int) writes 0/1 even when preds are booleans (True/False)
    submission = pd.DataFrame({"id": ids.astype(np.int64), "target": preds.astype(int)})

    # save without pandas index column; the folder (e.g. submissions/) is
    # not in git, so create it if it does not exist yet
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    submission.to_csv(path, index = False)

    return submission







import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.base import clone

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

    # candidate thresholds
    thresholds = np.arange(0.05, 0.96, 0.01)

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




